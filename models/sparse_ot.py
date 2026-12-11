"""Quadratically regularised UNBALANCED optimal transport for the patch -> slot router (2026-10-29, stage V6 addendum SOT).

Used by SemanticSinkhornRouter when `sparse_ot_gamma` is given (flag --routing_sparse_ot_gamma_per_eps): the plan used downstream is the
solution of
    min_{P >= 0}  <P, C> + (gamma / 2) ||P||^2 + lam_a KL(P 1 || a) + lam_b KL(P^T 1 || b)
(rows = N patches, columns = M slots; generalised KL), instead of the entropic plan + top-p mask. The plan has exact zeros and an adaptive
number of slots per patch (Blondel, Seguy & Rolet, AISTATS 2018, quadratic-regularised OT; KL-relaxed marginals as in Chizat et al. 2018;
the unbalanced quadratic combination is our derivation, checked against a direct primal solve in
result/analysis/textdiag_2026-10/stageSOT/check_qot_fast.py).
Dual:  max_{f, g}  - lam_a sum_n a_n (exp(-f_n / lam_a) - 1) - lam_b sum_m b_m (exp(-g_m / lam_b) - 1)
                   - (1 / (2 gamma)) sum_{n,m} [f_n + g_m - C_nm]_+^2 ,     P_nm = [f_n + g_m - C_nm]_+ / gamma.
lam_a = None means a hard row marginal; lam_b must be finite (relaxed columns).

Solver: rows eliminated EXACTLY and loop-free (G_k = g_k - C_nk sorted descending, S_j = top-j partial sum; on the segment where exactly the
top j entries are active the root of (1/gamma) sum_k [x + G_k]_+ = a_n exp(-x / lam_a) is x_j = lam_a W(z_j) - S_j / j with
z_j = (gamma a_n / (j lam_a)) exp(S_j / (j lam_a)), W = Lambert W; hard rows x_j = (gamma a_n - S_j) / j; the segment containing its own x_j
is the root), then damped Newton in the M column potentials with a parallel backtracking line search; fixed iteration counts, no host
synchronisation, float64 inside. Gradient: solved without gradient, then one Newton step in g and in each row from the optimum WITH gradient
(their derivative w.r.t. C equals the implicit-function derivative). Verified range: gamma >= 0.5 (8 iterations reach 1e-16 at gamma >= 10).
"""
import torch


def _lambert_w(L, n_iter=8):
    """Principal W(z) for z = exp(L) > 0, given L (any real), elementwise. L <= 1: Newton on w e^w - z from w0 = log1p(z) >= W (convex,
    monotone from the right). L > 1: Newton on w + log w - L from w0 = L - log L <= W (concave, monotone from the left)."""
    Ls = L.clamp_max(1.0)
    z = torch.exp(Ls)
    w = torch.log1p(z)
    for _ in range(n_iter):
        ew = torch.exp(w)
        w = w - (w * ew - z) / (ew * (w + 1.0))
    Lb = L.clamp_min(1.0)
    v = Lb - torch.log(Lb)
    for _ in range(n_iter):
        v = v - (v + torch.log(v) - Lb) * v / (v + 1.0)
    return torch.where(L <= 1.0, w, v)


def _h(x, G, rhs_scale, lam, gamma):
    """h(x) = (1/gamma) sum_k [x + G_k]_+ - rhs(x) and h'(x) (same as qot._h)."""
    z = x.unsqueeze(-1) + G
    s = z.clamp_min(0).sum(-1) / gamma
    if lam is None:
        r, dr = rhs_scale, torch.zeros_like(x)
    else:
        r = rhs_scale * torch.exp(-x / lam); dr = -r / lam
    return s - r, (z > 0).to(x.dtype).sum(-1) / gamma - dr


def _row_root(G, a, lam, gamma, n_w=8):
    """Exact root x of h(x) = 0 per row, without gradient. G [..., K], a [...] (row marginals)."""
    K = G.shape[-1]
    Gs = G.sort(dim=-1, descending=True).values                                   # [..., K]
    S = Gs.cumsum(-1)
    j = torch.arange(1, K + 1, dtype=G.dtype, device=G.device)                    # [K]
    aa = a.unsqueeze(-1)
    if lam is None:
        x = (gamma * aa - S) / j
    else:
        L = torch.log(gamma * aa / (j * lam)) + S / (j * lam)
        x = lam * _lambert_w(L, n_w) - S / j                                       # [..., K]
    nxt = torch.cat([Gs[..., 1:], torch.full_like(Gs[..., :1], -float("inf"))], -1)
    viol = (-(x + Gs)).clamp_min(0) + (x + nxt).clamp_min(0)                       # 0 on the consistent segment
    k = viol.argmin(-1, keepdim=True)
    return x.gather(-1, k).squeeze(-1)


def _solve_rows(G, a, lam, gamma):
    """Row potentials: exact root without gradient, then ONE Newton step with gradient (implicit derivative w.r.t. G)."""
    with torch.no_grad():
        x = _row_root(G.detach(), a, lam, gamma)
    hv, dh = _h(x, G, a, lam, gamma)
    return x - hv / dh.clamp_min(1e-12)


def _semi_dual(g, C, a, b, gamma, lam_a, lam_b, need_h=True):
    f = _solve_rows(g.unsqueeze(-2) - C, a, lam_a, gamma)                         # [B, N]
    Z = f.unsqueeze(-1) + g.unsqueeze(-2) - C                                     # [B, N, M]
    Zp = Z.clamp_min(0)
    col = Zp.sum(-2) / gamma                                                      # [B, M]
    if lam_b is None:
        rb, drb = b, torch.zeros_like(g)
    else:
        rb = b * torch.exp(-g / lam_b); drb = -rb / lam_b
    grad = rb - col
    ta = (f * a).sum(-1) if lam_a is None else -lam_a * (a * (torch.exp(-f / lam_a) - 1)).sum(-1)
    tb = (g * b).sum(-1) if lam_b is None else -lam_b * (b * (torch.exp(-g / lam_b) - 1)).sum(-1)
    D = ta + tb - (Zp ** 2).sum((-2, -1)) / (2 * gamma)
    if not need_h:
        return f, D, grad, None
    act = (Z > 0).to(C.dtype)
    rho = torch.zeros_like(f) if lam_a is None else (Zp.sum(-1) / gamma) / lam_a
    den = (act.sum(-1) / gamma + rho).clamp_min(1e-12)
    dfdg = -(act / gamma) / den.unsqueeze(-1)
    dcol = (torch.diag_embed(act.sum(-2)) + torch.einsum("bnm,bnk->bmk", act, dfdg)) / gamma
    H = torch.diag_embed(drb) - dcol
    return f, D, grad, H


def sparse_uot_plan(C, a, b, gamma, lam_a=None, lam_b=1.0, n_outer=20, n_ls=8):
    """C [B, N, M], a [B, N], b [B, M]. Returns P [B, N, M] (>= 0, exact zeros; C's dtype), f [B, N], g [B, M] (float64) and the
    column optimality residual [B] (float64, no gradient). Computed in float64. lam_b must be finite (relaxed columns)."""
    assert lam_b is not None, "hard column marginals are not supported"
    dt = C.dtype
    C = C.double(); a = a.double(); b = b.double()
    B, N, M = C.shape
    eye = torch.eye(M, dtype=C.dtype, device=C.device)
    ts = 0.5 ** torch.arange(n_ls, dtype=C.dtype, device=C.device)               # [n_ls]
    with torch.no_grad():
        Cd = C.detach()
        g = torch.zeros(B, M, dtype=C.dtype, device=C.device)
        Ck = Cd.unsqueeze(0).expand(n_ls, B, N, M).reshape(n_ls * B, N, M)
        ak = a.unsqueeze(0).expand(n_ls, B, N).reshape(n_ls * B, N)
        bk = b.unsqueeze(0).expand(n_ls, B, M).reshape(n_ls * B, M)
        for _ in range(n_outer):
            _, D, grad, H = _semi_dual(g, Cd, a, b, gamma, lam_a, lam_b)
            damp = 1e-6 * H.diagonal(dim1=-2, dim2=-1).abs().amax(-1, keepdim=True).unsqueeze(-1) * eye
            step = torch.linalg.solve(-(H - damp), grad.unsqueeze(-1)).squeeze(-1)    # ascent direction [B, M]
            gc = g.unsqueeze(0) + ts.view(-1, 1, 1) * step.unsqueeze(0)               # [n_ls, B, M]
            _, Dc, _, _ = _semi_dual(gc.reshape(n_ls * B, M), Ck, ak, bk, gamma, lam_a, lam_b, need_h=False)
            Dc = Dc.view(n_ls, B)
            ok = Dc >= D.unsqueeze(0) + 1e-4 * ts.view(-1, 1) * (grad * step).sum(-1).unsqueeze(0)    # [n_ls, B]
            first = torch.where(ok.any(0), ok.to(torch.int64).argmax(0), torch.full_like(ok[0], n_ls, dtype=torch.int64))
            t = torch.where(first < n_ls, ts[first.clamp_max(n_ls - 1)], torch.zeros_like(D))
            g = g + t.unsqueeze(-1) * step
        _, _, _, H = _semi_dual(g, Cd, a, b, gamma, lam_a, lam_b)
    f, _, grad, _ = _semi_dual(g, C, a, b, gamma, lam_a, lam_b, need_h=False)
    g1 = g + torch.linalg.solve(-(H - 1e-12 * eye), grad.unsqueeze(-1)).squeeze(-1)
    f1 = _solve_rows(g1.unsqueeze(-2) - C, a, lam_a, gamma)
    P = (f1.unsqueeze(-1) + g1.unsqueeze(-2) - C).clamp_min(0) / gamma
    with torch.no_grad():                                                         # column optimality residual (0 at the optimum)
        resid = (P.sum(-2) - (b if lam_b is None else b * torch.exp(-g1 / lam_b))).abs().amax(-1)
    return P.to(dt), f1, g1, resid
