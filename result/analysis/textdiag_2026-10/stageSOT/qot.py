"""Stage SOT (plan v3 §00.6, 2026-10-28): quadratically regularised UNBALANCED OT for the patch -> slot router, batched in PyTorch.

Primal (per image; rows = N patches, columns = M slots; generalised KL(q || p) = sum q log(q/p) - q + p):
    min_{P >= 0}  <P, C> + (gamma / 2) ||P||^2 + lam_a KL(P 1 || a) + lam_b KL(P^T 1 || b)
Dual (concave, C^1):
    max_{f, g}  - lam_a sum_n a_n (exp(-f_n / lam_a) - 1) - lam_b sum_m b_m (exp(-g_m / lam_b) - 1)
                - (1 / (2 gamma)) sum_{n,m} [f_n + g_m - C_nm]_+^2
Plan from the potentials:  P_nm = [f_n + g_m - C_nm]_+ / gamma   (exact zeros -> per-row sparsity).
lam = None means a hard marginal (the exp term is replaced by the linear term <f, a>). Supported: hard or relaxed ROWS with RELAXED
columns (lam_b finite). Hard column marginals are not supported (the semi-dual in g is flat along a column with no active row).
Solver: block-coordinate ascent (all rows, then all columns, like Sinkhorn), each block a monotone 1-D equation
    row n:  r(f_n) := (1/gamma) sum_m [f_n + g_m - C_nm]_+ = a_n exp(-f_n / lam_a)      (hard: = a_n)
solved by a few safeguarded Newton steps (left side is convex, increasing, piecewise linear in f_n; right side decreasing).
Differentiable by unrolling (as the entropic router is). Reference: Blondel, Seguy & Rolet, AISTATS 2018 (quadratic-regularised OT,
dual / semi-dual); unbalanced KL marginals as in Chizat et al. 2018. The UOT + quadratic combination here is our own derivation
and is checked against a direct primal solve (scipy) in check_qot.py.
"""
import torch


def _h(x, G, rhs_scale, lam, gamma):
    """h(x) = (1/gamma) sum_k [x + G_k]_+ - rhs(x) and h'(x); h is strictly increasing wherever rhs depends on x or an entry is active."""
    z = x.unsqueeze(-1) + G
    s = z.clamp_min(0).sum(-1) / gamma
    if lam is None:
        r, dr = rhs_scale, torch.zeros_like(x)
    else:
        r = rhs_scale * torch.exp(-x / lam); dr = -r / lam
    return s - r, (z > 0).to(x.dtype).sum(-1) / gamma - dr


def _solve_1d(x0, G, w, rhs_scale, lam, gamma, n_newton):
    """Solve h(x) = 0 for x (batched over leading dims), G = (other potential - C) along the summed axis k ([..., K]).
    Bracket + bisection without gradient (robust: h is increasing), then ONE Newton step with gradient from the bracketed root, whose
    derivative w.r.t. G equals the implicit-function derivative at the root. `n_newton` = bisection halvings / 4."""
    with torch.no_grad():
        Gd = G.detach(); rs = rhs_scale.detach() if torch.is_tensor(rhs_scale) else rhs_scale
        lo = (-Gd).min(-1).values - 1.0                                      # every entry inactive: h(lo) = -rhs < 0
        step = torch.ones_like(lo)
        hi = lo + step
        for _ in range(64):                                                  # expand until h(hi) >= 0
            hv, _ = _h(hi, Gd, rs, lam, gamma)
            need = hv < 0
            if not bool(need.any()):
                break
            step = torch.where(need, step * 2, step); hi = torch.where(need, lo + step, hi)
        for _ in range(max(30, 4 * n_newton)):
            mid = 0.5 * (lo + hi); hv, _ = _h(mid, Gd, rs, lam, gamma)
            lo = torch.where(hv < 0, mid, lo); hi = torch.where(hv < 0, hi, mid)
        x = 0.5 * (lo + hi)
    hv, dh = _h(x, G, rhs_scale, lam, gamma)
    return x - hv / dh.clamp_min(1e-12)


def _semi_dual(g, C, a, b, gamma, lam_a, lam_b, n_newton):
    """Row potentials f(g) by the exact 1-D solve, the semi-dual value D(g) = D(f(g), g), its gradient and Hessian in g ([B, M, M])."""
    f = _solve_1d(None, g.unsqueeze(1) - C, None, a, lam_a, gamma, n_newton)                  # [B, N]
    Z = f.unsqueeze(-1) + g.unsqueeze(1) - C                                                  # [B, N, M]
    act = (Z > 0).to(C.dtype)
    col = Z.clamp_min(0).sum(1) / gamma                                                       # [B, M]
    if lam_b is None:
        rb, drb = b, torch.zeros_like(g)
    else:
        rb = b * torch.exp(-g / lam_b); drb = -rb / lam_b
    grad = rb - col                                                                           # dD/dg (envelope theorem)
    # df_n/dg_k = -(act_nk / gamma) / (|S_n| / gamma + rho_n), rho_n = d(rhs)/d(-f) = r_n / lam_a (0 for a hard row)
    r_row = Z.clamp_min(0).sum(-1) / gamma
    rho = torch.zeros_like(f) if lam_a is None else r_row / lam_a
    den = (act.sum(-1) / gamma + rho).clamp_min(1e-12)                                        # [B, N]
    dfdg = -(act / gamma) / den.unsqueeze(-1)                                                 # [B, N, M]
    # d col_m / d g_k = (1/gamma) sum_n act_nm (delta_mk + dfdg_nk)
    dcol = (torch.diag_embed(act.sum(1)) + torch.einsum("bnm,bnk->bmk", act, dfdg)) / gamma
    H = torch.diag_embed(drb) - dcol                                                          # negative semi-definite
    ta = (f * a).sum(-1) if lam_a is None else -lam_a * (a * (torch.exp(-f / lam_a) - 1)).sum(-1)
    tb = (g * b).sum(-1) if lam_b is None else -lam_b * (b * (torch.exp(-g / lam_b) - 1)).sum(-1)
    D = ta + tb - (Z.clamp_min(0) ** 2).sum((1, 2)) / (2 * gamma)
    return f, D, grad, H


def qot_plan(C, a, b, gamma, lam_a=None, lam_b=None, n_outer=30, n_newton=8, f0=None, g0=None):
    """C [B, N, M], a [B, N], b [B, M] (non-negative marginals). Returns P [B, N, M] (>= 0, exact zeros), f [B, N], g [B, M].
    Semi-dual damped Newton in the M column potentials (rows eliminated exactly), without gradient; then one Newton step in g and the row
    solve with gradient from the optimum, which reproduces the implicit-function derivative of (f*, g*) w.r.t. C."""
    B, N, M = C.shape
    with torch.no_grad():
        Cd = C.detach()
        g = torch.zeros(B, M, dtype=C.dtype, device=C.device) if g0 is None else g0.detach()
        ridge = 1e-9 * torch.eye(M, dtype=C.dtype, device=C.device)
        for _ in range(n_outer):
            f, D, grad, H = _semi_dual(g, Cd, a, b, gamma, lam_a, lam_b, n_newton)
            if float(grad.abs().max()) < 1e-13:
                break
            # damped Newton: a column with no active row has zero curvature (hard marginal) -> relative damping keeps the step finite
            damp = 1e-3 * H.diagonal(dim1=-2, dim2=-1).abs().amax(-1, keepdim=True).unsqueeze(-1) * torch.eye(M, dtype=C.dtype, device=C.device)
            step = torch.linalg.solve(-(H - ridge - damp), grad.unsqueeze(-1)).squeeze(-1)    # ascent direction
            t = torch.ones(B, 1, dtype=C.dtype, device=C.device)
            for _ in range(30):                                                               # backtracking (Armijo) per image
                _, Dn, _, _ = _semi_dual(g + t * step, Cd, a, b, gamma, lam_a, lam_b, n_newton)
                ok = Dn >= D + 1e-4 * t.squeeze(-1) * (grad * step).sum(-1)
                if bool(ok.all()):
                    break
                t = torch.where(ok.unsqueeze(-1), t, t * 0.5)
            g = g + t * step
        _, _, _, H = _semi_dual(g, Cd, a, b, gamma, lam_a, lam_b, n_newton)
    # one Newton step with gradient (H detached): g1 = g* - H^{-1} grad(g*; C)  ->  dg1/dC = implicit derivative at the optimum
    f, _, grad, _ = _semi_dual(g, C, a, b, gamma, lam_a, lam_b, n_newton)
    g1 = g + torch.linalg.solve(-(H - 1e-9 * torch.eye(M, dtype=C.dtype, device=C.device)), grad.unsqueeze(-1)).squeeze(-1)
    f1 = _solve_1d(None, g1.unsqueeze(1) - C, None, a, lam_a, gamma, n_newton)
    P = (f1.unsqueeze(-1) + g1.unsqueeze(1) - C).clamp_min(0) / gamma
    return P, f1, g1


def primal_objective(P, C, a, b, gamma, lam_a=None, lam_b=None):
    def kl(q, p):
        return (q * (q.clamp_min(1e-30).log() - p.clamp_min(1e-30).log()) - q + p).sum(-1)
    o = (P * C).sum((1, 2)) + 0.5 * gamma * (P ** 2).sum((1, 2))
    if lam_a is not None:
        o = o + lam_a * kl(P.sum(-1), a)
    if lam_b is not None:
        o = o + lam_b * kl(P.sum(1), b)
    return o


def dual_objective(f, g, C, a, b, gamma, lam_a=None, lam_b=None):
    ta = (f * a).sum(-1) if lam_a is None else -lam_a * (a * (torch.exp(-f / lam_a) - 1)).sum(-1)
    tb = (g * b).sum(-1) if lam_b is None else -lam_b * (b * (torch.exp(-g / lam_b) - 1)).sum(-1)
    return ta + tb - ((f.unsqueeze(-1) + g.unsqueeze(1) - C).clamp_min(0) ** 2).sum((1, 2)) / (2 * gamma)
