import sys, torch, importlib.util; sys.path.insert(0, "/home/yschoi/gdna_textdiag")
from models.semantic_router import _log_sinkhorn as _LS; LS0 = _LS
LS = LS0
def run(C, cnull, eps, elig=None):
    N, M = C.shape
    logK = torch.cat([-C / eps, torch.full((N, 1), -cnull / eps)], 1)[None]
    if elig is not None:
        logK[0, ~elig, M] = -1e30          # null not allowed (finite stand-in for the check)
    la = torch.log(torch.full((1, N), 1.0 / N)); lb = torch.log(torch.cat([torch.full((M,), 1.0 / M), torch.tensor([1e-12])]))[None]
    free = torch.zeros(M + 1, dtype=torch.bool); free[M] = True
    P = LS(logK, la, lb, 20, eps, 1.0, 1.0, free)[0].exp()
    row = P.sum(1); share = P[:, M] / row
    return P, row, share
def cur(C, eps):
    N, M = C.shape
    P = LS((-C / eps)[None], torch.log(torch.full((1, N), 1.0 / N)), torch.log(torch.full((1, M), 1.0 / M)), 20, eps, 1.0, 1.0)[0].exp()
    return P.sum(1)
N = 196
# (1) supervision counterexample: all patches perfect on local 1, cnull = 0
C = torch.tensor([[0., 2, 2, 2]]).repeat(N, 1)
for eps in (1.0, 0.1):
    P, row, sh = run(C, 0.0, eps); print(f"[1] eps {eps}: null share mean {sh.mean():.4f}; row mass free-null {row.mean():.5f} vs CURRENT {cur(C, eps).mean():.5f}")
# (2) mixed: 80% well matched (cyclic slots), 20% poorly matched; cnull = mean+std of best cost (correction 0)
torch.manual_seed(0)
C = torch.full((N, 4), 2.0); good = torch.arange(N) < int(.8 * N)
for n in range(N):
    if good[n]: C[n, n % 4] = 0.2
    else: C[n] = torch.tensor([1.5, 1.8, 1.8, 1.8])[torch.randperm(4)]
b = C.min(1).values; cn = float(b.mean() + b.std(correction=0)); E = b > cn
print(f"[2] cnull {cn:.3f}, eligible {int(E.sum())} (all poorly matched: {bool((E == ~good).all())})")
for eps in (1.0, 0.1):
    for lab, el in (("free, no E", None), ("free + E mask", E)):
        P, row, sh = run(C, cn, eps, el)
        print(f"    eps {eps} {lab}: null share good {sh[good].mean():.4f} / poor {sh[~good].mean():.4f}; row mass good {row[good].mean():.5f} poor {row[~good].mean():.5f} (CURRENT {cur(C,eps)[good].mean():.5f} / {cur(C,eps)[~good].mean():.5f})")
# (3) eligible-patch null share vs cnull: does the cost matter once E holds?
for eps in (1.0, 0.1):
    print(f"[3] eps {eps}: poor-patch null share for cnull in (0.5, 1.0, 1.5, 2.0, 3.0):",
          [round(float(run(C, c, eps, E)[2][~good].mean()), 4) for c in (0.5, 1.0, 1.5, 2.0, 3.0)])
