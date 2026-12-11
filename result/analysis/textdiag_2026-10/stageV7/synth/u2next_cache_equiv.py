"""Synthetic check (no data, no model; CPU): cached vs uncached reads of orthogonally parametrised maps with a loss that DOES depend on Q.
Four maps Q_m (768 x 512, torch orthogonal parametrisation, as the U2 banks), fixed centroids E, five reads of the bank per step, each
compared with its own fixed random target T_j:  loss = sum_j w_j * || E Q^T - T_j ||^2  (||E Q^T||^2 alone is invariant to Q and would be a
weak test). Checks: bank values, loss, gradients on the underlying parameters, parameters after one Adam step, state-dict keys.
Hazards shown: (H1) a no-grad first read inside the cached context makes a later grad-enabled read return a tensor without a graph;
(H2) the context is process-wide: any other parametrised module read inside it is cached too (a stale value after an in-place change)."""
import copy, sys, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import orthogonal
torch.manual_seed(0); torch.set_num_threads(4); ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)
maps0 = nn.ModuleList([orthogonal(nn.Linear(512, 768, bias=False)) for _ in range(4)]).double()
E = F.normalize(torch.randn(4, 64, 512, dtype=torch.float64), dim=-1); T = torch.randn(5, 4, 64, 768, dtype=torch.float64) * .05; W = [1.0, .5, 2.0, .25, 1.5]
def bank(maps):
    return torch.stack([maps[m](E[m]) for m in range(4)])
def step(cached):
    maps = copy.deepcopy(maps0); opt = torch.optim.Adam(maps.parameters(), lr=1e-3); opt.zero_grad()
    def loss_fn():
        bs = [bank(maps) for _ in range(5)]
        return sum(w * (b - t).pow(2).sum() for w, b, t in zip(W, bs, T)), bs[0].detach().clone()
    if cached:
        with parametrize.cached():
            loss, b0 = loss_fn(); loss.backward()                       # the context ends before the optimiser step
    else:
        loss, b0 = loss_fn(); loss.backward()
    g = [p.grad.detach().clone() for p in maps.parameters()]; opt.step()
    return float(loss), b0, g, [p.detach().clone() for p in maps.parameters()], sorted(maps.state_dict().keys())
lu, bu_, gu, pu, ku = step(False); lc, bc, gc, pc, kc = step(True)
gmax = max(float((a - b).abs().max()) for a, b in zip(gu, gc)); gref = max(float(a.abs().max()) for a in gu)
check("bank values equal", torch.equal(bu_, bc)); check("loss equal within 1e-12 relative", abs(lu - lc) <= 1e-12 * abs(lu), f"({lu:.10f} vs {lc:.10f})")
check("gradients on the Q parameters equal within 1e-9 relative", gmax <= 1e-9 * gref, f"(max abs diff {gmax:.3e}, max |grad| {gref:.3e})")
check("gradient is non-trivial (the loss depends on Q)", gref > 1e-3)
check("parameters after one Adam step equal within 1e-9", max(float((a - b).abs().max()) for a, b in zip(pu, pc)) <= 1e-9)
check("state-dict keys unchanged", ku == kc)
maps = copy.deepcopy(maps0)
with parametrize.cached():
    with torch.no_grad():
        _ = bank(maps)
    b = bank(maps)
check("H1 demonstrated: after a no-grad first read the cached grad read has no graph (so the first read must be grad-enabled)", not b.requires_grad)
other = orthogonal(nn.Linear(8, 8, bias=False)).double()
with parametrize.cached():
    w1 = other.weight.clone()
    with torch.no_grad():
        other.parametrizations.weight.original.add_(1.0)
    w2 = other.weight.clone()
w3 = other.weight.clone()
check("H2 demonstrated: an unrelated parametrised weight is cached too and goes stale inside the context", torch.equal(w1, w2) and not torch.equal(w2, w3))
print("CACHE EQUIV", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
