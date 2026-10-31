"""Correctness checks for qot.py (no model): (1) small random problems against a direct primal solve with scipy (L-BFGS-B, P >= 0):
plan and objective must match; (2) duality gap and optimality conditions on N = 196, M = 4, B = 64 problems with costs in [0, 2];
(3) hard row marginals (relaxed columns); (4) gradient check of the unrolled solver w.r.t. C (finite differences). Exits non-zero on any failure."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from scipy.optimize import minimize
from qot import qot_plan, primal_objective, dual_objective

torch.set_default_dtype(torch.float64)
fails = []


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
    return r.x.reshape(N, M), r.fun


# (1) small problems, relaxed both sides (lam 1) and gamma in a range that gives sparse plans
rng = np.random.default_rng(0)
for t in range(6):
    N, M = 6, 4; C = rng.uniform(0, 2, (N, M)); a = np.full(N, 1 / N); b = np.full(M, 1 / M); gamma = [0.5, 2.0, 8.0][t % 3]
    Pq, f, g = qot_plan(torch.tensor(C)[None], torch.tensor(a)[None], torch.tensor(b)[None], gamma, 1.0, 1.0, n_outer=60, n_newton=12)
    Ps, fs = scipy_primal(C, a, b, gamma, 1.0, 1.0)
    po = float(primal_objective(Pq, torch.tensor(C)[None], torch.tensor(a)[None], torch.tensor(b)[None], gamma, 1.0, 1.0))
    err = np.abs(Pq[0].numpy() - Ps).max(); dobj = po - fs
    print(f"small {t}: gamma {gamma}: max|P_qot - P_scipy| {err:.2e}; objective qot - scipy {dobj:+.2e}; zeros {int((Pq[0] == 0).sum())}/{N*M}")
    if err > 1e-5 or dobj > 1e-8:
        fails.append(("small", t, err, dobj))

# (2) realistic sizes: duality gap and optimality conditions
B, N, M = 64, 196, 4
g0 = torch.Generator().manual_seed(1)
C = 2 * torch.rand(B, N, M, generator=g0); a = torch.full((B, N), 1 / N); b = torch.full((B, M), 1 / M)
for gamma in (0.02, 0.1, 0.5):
    P, f, g = qot_plan(C, a, b, gamma, 1.0, 1.0, n_outer=40, n_newton=10)
    gap = (primal_objective(P, C, a, b, gamma, 1.0, 1.0) - dual_objective(f, g, C, a, b, gamma, 1.0, 1.0)).abs().max().item()
    rr = (P.sum(-1) - a * torch.exp(-f / 1.0)).abs().max().item(); cr = (P.sum(1) - b * torch.exp(-g / 1.0)).abs().max().item()
    k = (P > 0).sum(-1).double()
    print(f"realistic gamma {gamma}: duality gap {gap:.2e}; row cond {rr:.2e}; col cond {cr:.2e}; slots per patch mean {k.mean():.2f} "
          f"(share k=1 {(k == 1).double().mean():.2f}); total mass {P.sum((1, 2)).mean():.3f}")
    if gap > 1e-7 or rr > 1e-8 or cr > 1e-8:
        fails.append(("realistic", gamma, gap, rr, cr))

# (3) hard ROW marginals with a relaxed column marginal (hard column marginals are not supported: the semi-dual is flat along an
#     empty column; the router relaxes columns, lam_b finite). Rows must sum exactly to a; columns satisfy their KL condition.
P, f, g = qot_plan(C[:4], a[:4], b[:4], 0.1, None, 1.0, n_outer=60, n_newton=10)
er, ec = (P.sum(-1) - a[:4]).abs().max().item(), (P.sum(1) - b[:4] * torch.exp(-g / 1.0)).abs().max().item()
print(f"hard rows, relaxed columns: row err {er:.2e}, col cond {ec:.2e}"); (er > 1e-7 or ec > 1e-7) and fails.append(("hard_rows", er, ec))

# (4) gradient of the unrolled solver w.r.t. C (finite differences on a small problem)
Cs = (2 * torch.rand(1, 8, 4, generator=g0)).requires_grad_(True); a8 = torch.full((1, 8), 1 / 8); b4 = torch.full((1, 4), 1 / 4)
W = torch.randn(1, 8, 4, generator=g0)
loss = lambda Cx: (qot_plan(Cx, a8, b4, 0.3, 1.0, 1.0, n_outer=60, n_newton=12)[0] * W).sum()
gr, = torch.autograd.grad(loss(Cs), Cs)
fd = torch.zeros_like(Cs); h = 1e-6
for i in range(8):
    for j in range(4):
        E = torch.zeros_like(Cs); E[0, i, j] = h
        fd[0, i, j] = (loss(Cs.detach() + E) - loss(Cs.detach() - E)) / (2 * h)
ge = (gr - fd).abs().max().item(); print(f"gradient vs finite differences: max abs err {ge:.2e} (scale {fd.abs().max().item():.2e})")
if ge > 1e-4 * max(1.0, fd.abs().max().item()):
    fails.append(("grad", ge))

print("FAILURES:", fails if fails else "none"); sys.exit(1 if fails else 0)
