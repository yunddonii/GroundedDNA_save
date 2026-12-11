"""Correctness checks for qot_fast.py (no model). Same checks as check_qot.py on the fast solver, plus agreement with qot.py in the
router regime and timing: (1) small problems vs a direct primal solve (scipy L-BFGS-B); (2) duality gap and optimality conditions,
N = 196, M = 4, B = 64, costs in [0, 2] and router-like narrow costs, gamma from 0.02 to 400; (3) hard rows, relaxed columns;
(4) gradient vs finite differences (relaxed and hard rows); (5) plan agreement with qot.qot_plan; (6) float32 in -> float32 out with a
gradient; (7) Lambert W against the defining equation; (8) wall time per call (CPU here). Exits non-zero on any failure."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from qot import qot_plan, primal_objective, dual_objective
from qot_fast import qot_plan_fast, _lambert_w
from scipy.optimize import minimize


def scipy_primal(C, a, b, gamma, lam_a, lam_b):
    N, M = C.shape
    def obj(x):
        P = x.reshape(N, M); r, c = P.sum(1), P.sum(0)
        o = (P * C).sum() + 0.5 * gamma * (P ** 2).sum()
        gr = C + gamma * P
        if lam_a is not None:
            o += lam_a * (r * np.log(np.maximum(r, 1e-300) / a) - r + a).sum(); gr = gr + lam_a * np.log(np.maximum(r, 1e-300) / a)[:, None]
        if lam_b is not None:
            o += lam_b * (c * np.log(np.maximum(c, 1e-300) / b) - c + b).sum(); gr = gr + lam_b * np.log(np.maximum(c, 1e-300) / b)[None, :]
        return o, gr.ravel()
    x0 = np.outer(a, b).ravel() / max(a.sum(), 1e-12)
    r = minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * (N * M), options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12))
    return r.x.reshape(N, M), r.fun  # copied from check_qot.py (importing it would run its checks and exit)

torch.set_default_dtype(torch.float64)
fails = []

# (7) Lambert W
L = torch.linspace(-40, 60, 20001)
w = _lambert_w(L, 8)
res = ((w + torch.log(w)) - L).abs().max().item()
print(f"lambert W: max |w + log w - L| over L in [-40, 60]: {res:.2e}; min w {w.min().item():.3e}")
res > 1e-10 and fails.append(("lambert", res))

# (1) small problems vs scipy
rng = np.random.default_rng(0)
for t in range(9):
    N, M = 6, 4; C = rng.uniform(0, 2, (N, M)); a = np.full(N, 1 / N); b = np.full(M, 1 / M); gamma = [0.5, 2.0, 8.0][t % 3]
    lam_a = None if t >= 6 else 1.0
    Pq, f, g = qot_plan_fast(torch.tensor(C)[None], torch.tensor(a)[None], torch.tensor(b)[None], gamma, lam_a, 1.0, n_outer=30)
    Ps, fs = scipy_primal(C, a, b, gamma, lam_a, 1.0) if lam_a is not None else (None, None)
    if Ps is None:
        continue
    po = float(primal_objective(Pq, torch.tensor(C)[None], torch.tensor(a)[None], torch.tensor(b)[None], gamma, lam_a, 1.0))
    err = np.abs(Pq[0].numpy() - Ps).max(); dobj = po - fs
    print(f"small {t}: gamma {gamma}: max|P_fast - P_scipy| {err:.2e}; objective fast - scipy {dobj:+.2e}; zeros {int((Pq[0] == 0).sum())}/{N*M}")
    if err > 1e-5 or dobj > 1e-8:
        fails.append(("small", t, err, dobj))

# (2) + (5) realistic sizes
B, N, M = 64, 196, 4
g0 = torch.Generator().manual_seed(1)
a = torch.full((B, N), 1 / N); b = torch.full((B, M), 1 / M)
costs = {"uniform[0,2]": 2 * torch.rand(B, N, M, generator=g0),
         "router-like": (0.8 + 0.05 * torch.randn(B, N, M, generator=g0) + 0.05 * torch.randn(B, 1, M, generator=g0)).clamp(0, 2)}
for name, C in costs.items():
    for gamma in (0.02, 0.5, 10.0, 40.0, 400.0):
        P, f, g = qot_plan_fast(C, a, b, gamma, 1.0, 1.0)
        gap = (primal_objective(P, C, a, b, gamma, 1.0, 1.0) - dual_objective(f, g, C, a, b, gamma, 1.0, 1.0)).abs().max().item()
        rr = (P.sum(-1) - a * torch.exp(-f)).abs().max().item(); cr = (P.sum(1) - b * torch.exp(-g)).abs().max().item()
        Pr, _, _ = qot_plan(C, a, b, gamma, 1.0, 1.0, n_outer=40, n_newton=10)
        agree = (P - Pr).abs().max().item() / Pr.abs().max().item()
        k = (P > 0).sum(-1).double()
        print(f"{name} gamma {gamma}: gap {gap:.1e}; row {rr:.1e}; col {cr:.1e}; rel |P_fast - P_qot| {agree:.1e}; slots/patch {k.mean():.2f}; "
              f"mass {P.sum((1, 2)).mean():.3f}")
        if gap > 1e-9 or rr > 1e-10 or cr > 1e-9 or agree > 1e-6:
            fails.append(("realistic", name, gamma, gap, rr, cr, agree))

# (3) hard rows, relaxed columns
C = costs["uniform[0,2]"]
P, f, g = qot_plan_fast(C[:4], a[:4], b[:4], 0.1, None, 1.0, n_outer=30)
er, ec = (P.sum(-1) - a[:4]).abs().max().item(), (P.sum(1) - b[:4] * torch.exp(-g)).abs().max().item()
print(f"hard rows, relaxed columns: row err {er:.2e}, col cond {ec:.2e}"); (er > 1e-9 or ec > 1e-9) and fails.append(("hard_rows", er, ec))

# (4) gradient vs finite differences
for lam_a, gamma in ((1.0, 0.3), (None, 0.3), (1.0, 40.0 / 196 * 8)):
    Cs = (2 * torch.rand(1, 8, 4, generator=g0)).requires_grad_(True); a8 = torch.full((1, 8), 1 / 8); b4 = torch.full((1, 4), 1 / 4)
    W = torch.randn(1, 8, 4, generator=g0)
    loss = lambda Cx: (qot_plan_fast(Cx, a8, b4, gamma, lam_a, 1.0, n_outer=30)[0] * W).sum()
    gr, = torch.autograd.grad(loss(Cs), Cs)
    fd = torch.zeros_like(Cs); h = 1e-6
    for i in range(8):
        for j in range(4):
            E = torch.zeros_like(Cs); E[0, i, j] = h
            fd[0, i, j] = (loss(Cs.detach() + E) - loss(Cs.detach() - E)) / (2 * h)
    ge = (gr - fd).abs().max().item(); nz = int((qot_plan_fast(Cs.detach(), a8, b4, gamma, lam_a, 1.0)[0] == 0).sum())
    print(f"gradient (lam_a {lam_a}, gamma {gamma:.3f}, zeros {nz}/32): max abs err {ge:.2e} (scale {fd.abs().max().item():.2e})")
    if ge > 1e-5 * max(1.0, fd.abs().max().item()):
        fails.append(("grad", lam_a, gamma, ge))

# (6) float32 in -> float32 out, gradient reaches a float32 leaf
C32 = (0.8 + 0.05 * torch.randn(4, 196, 4, generator=g0)).float().requires_grad_(True)
P32, _, _ = qot_plan_fast(C32, a[:4].float(), b[:4].float(), 40.0, 1.0, 1.0)
(P32 * C32.detach()).sum().backward()
ok32 = P32.dtype == torch.float32 and C32.grad is not None and C32.grad.dtype == torch.float32 and bool(torch.isfinite(C32.grad).all())
print(f"float32: out dtype {P32.dtype}, grad dtype {None if C32.grad is None else C32.grad.dtype}, finite {ok32}"); ok32 or fails.append(("fp32",))

# (8) timing, B = 64 (CPU, float64 inside)
C = costs["router-like"]
for fn, nm in ((lambda: qot_plan_fast(C, a, b, 40.0, 1.0, 1.0), "fast"), (lambda: qot_plan(C, a, b, 40.0, 1.0, 1.0, n_outer=40, n_newton=10), "qot.py")):
    fn(); t0 = time.perf_counter(); fn(); print(f"time per call ({nm}, CPU, B 64): {time.perf_counter() - t0:.3f} s")

print("FAILURES:", fails if fails else "none"); sys.exit(1 if fails else 0)
