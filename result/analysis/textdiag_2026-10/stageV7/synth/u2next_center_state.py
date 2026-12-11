"""Executable specification of the proposed mean state for 'centring on the sphere' (no data, no model; CPU). One state per modality.
  state    m [L, D] (zeros), steps (0); beta = .99 (the recipe's codebook EMA decay; a constant fixed here, not tuned)
  write    exactly once per optimiser step and modality, by the PRIMARY caption-routed training forward, BEFORE its own lookup:
           xbar = mean over the valid rows of the raw local tokens (detached); m <- beta m + (1 - beta) xbar; steps <- steps + 1.
           A batch with no valid row leaves the state untouched. No other forward (paired view, caption-free, evaluation) writes.
  read     mu = m / (1 - beta^steps) if steps > 0 else 0   (bias-corrected; after the first write mu equals that batch's mean)
  project  u = s (z - mu) / max(|z - mu|, eps);  a zero residual stays zero
Checks below; the last block is a toy of the estimator's lag on a decaying common component (one fixed direction; not the real tokens)."""
import math, sys, torch
torch.manual_seed(0); ok = True; L, D, B, S, EPS, BETA = 4, 32, 16, math.sqrt(32), 1e-6, .99
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)
class CenterState:
    def __init__(self):
        self.m = torch.zeros(L, D, dtype=torch.float64); self.steps = 0
    def write(self, x, mask=None):
        rows = x if mask is None else x[mask]
        if rows.shape[0] == 0:
            return
        self.m = BETA * self.m + (1 - BETA) * rows.detach().mean(0); self.steps += 1
    def mean(self):
        return self.m / (1 - BETA ** self.steps) if self.steps > 0 else torch.zeros_like(self.m)
    def project(self, z):
        r = z - self.mean(); return S * r / r.norm(dim=-1, keepdim=True).clamp_min(EPS)
    def state(self):
        return {"m": self.m.clone(), "steps": self.steps}
    def load(self, st):
        self.m = st["m"].clone(); self.steps = int(st["steps"])
def batch(shift=3.0):
    return torch.randn(B, L, D, dtype=torch.float64) + shift
c = CenterState(); x1 = batch(); c.write(x1)
check("a: after the first write the bias-corrected mean equals that batch's mean (the first lookup is centred)", torch.allclose(c.mean(), x1.mean(0), atol=1e-12))
u = c.project(x1); check("a: projected tokens lie on the sphere and the batch is centred before projection", torch.allclose(u.norm(dim=-1), torch.full((B, L), S, dtype=torch.float64)) and float((x1 - c.mean()).mean(0).abs().max()) < 1e-12)
c = CenterState(); snaps_equal = True
for t in range(7):                                                   # the trainer's call pattern: primary, paired view, two caption-free forwards
    xb = batch(); c.write(xb); snap = c.mean().clone()
    for fwd in ("primary", "view2", "notext", "notext_view2"):
        _ = c.project(batch()); snaps_equal &= torch.equal(c.mean(), snap)
check("b: one write per optimiser step under the four-forward pattern; every forward of a step reads the same snapshot", c.steps == 7 and snaps_equal)
rows = batch(); full = c.project(rows); perm = torch.randperm(B); part = c.project(rows[perm][:5])
check("c: frozen evaluation is row-wise: independent of batch order and composition, and it does not write", torch.equal(full[perm][:5], part) and c.steps == 7)
xs = [batch() for _ in range(9)]
a = CenterState(); [a.write(x) for x in xs]
b1 = CenterState(); [b1.write(x) for x in xs[:4]]; st = b1.state(); b2 = CenterState(); b2.load(st); [b2.write(x) for x in xs[4:]]
check("d: save / reload continuation equals the uninterrupted run exactly", torch.equal(a.m, b2.m) and a.steps == b2.steps and torch.equal(a.mean(), b2.mean()))
b3 = CenterState(); b3.m = st["m"].clone(); [b3.write(x) for x in xs[4:]]          # negative control: the count is not restored
check("d: negative control - restoring the vectors without the step count gives a different mean", not torch.allclose(a.mean(), b3.mean(), atol=1e-6))
t = CenterState(); t.write(batch(), mask=torch.zeros(B, dtype=torch.bool)); check("e: a batch with no valid caption leaves the text state untouched", t.steps == 0 and float(t.m.abs().sum()) == 0.0)
t.write(xs[0], mask=torch.arange(B) < 5); check("e: only valid rows enter the mean", torch.allclose(t.mean(), xs[0][:5].mean(0), atol=1e-12))
z = c.mean().unsqueeze(0).clone(); uz = c.project(z); check("f: a zero residual stays zero and finite", torch.isfinite(uz).all() and float(uz.abs().sum()) == 0.0)
e = CenterState(); check("f: before any write the mean is zero (an evaluation of an untrained model is uncentred - declared)", float(e.mean().abs().sum()) == 0.0)
# lag toy: common component a(t) along one direction decays 11.1 -> 4.3 over 210 steps while the per-token spread grows 5.6 -> 12.4
# (the norms measured at initialisation and at the v3 smoke end); residual common share after centring = e^2 / (e^2 + spread^2).
m, steps, worst, unc = 0.0, 0, 0.0, []
for tt in range(1, 701):
    f = min(1.0, tt / 210); a_t = 11.1 * (4.3 / 11.1) ** f; sp = 5.6 + (12.4 - 5.6) * f
    m = BETA * m + (1 - BETA) * a_t; steps += 1; est = m / (1 - BETA ** steps); res = (a_t - est) ** 2 / ((a_t - est) ** 2 + sp ** 2)
    worst = max(worst, res); unc.append(a_t ** 2 / (a_t ** 2 + sp ** 2))
    if tt in (1, 70, 210, 700):
        print(f"   lag toy step {tt:3d}: true {a_t:5.2f} estimate {est:5.2f} residual common share {res:.4f} (uncentred {unc[-1]:.3f})")
check("g: lag toy - the residual common share stays below 5 % at every step (uncentred: .80 at the start, .11 at step 210)", worst < .05, f"(worst {worst:.4f})")
print("CENTER STATE SPEC", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
