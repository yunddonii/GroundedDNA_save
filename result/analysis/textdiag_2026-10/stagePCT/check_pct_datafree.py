"""PCT data-free check (2026-11-05; decision_pcs_completed_textonly_20261105). CPU, synthetic tensors, real classes through the overlay loss; no checkpoint, data file, trainer or model forward. Bounded: pair masks including filtered-empty rows and unknowns, finite gradients, scale insertion, calibration side effects, the original local / global path. Exit 0 only if every expectation holds."""
import copy, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); WT = "/home/yschoi/gdna_textdiag"; PM = os.path.join(os.path.dirname(HERE), "stagePCM")
for p in (WT, PM, HERE, OVL):
    sys.path.insert(0, p)
import numpy as np, torch, torch.nn.functional as F
import pcm_core as C
import pct_core as Q
assert Q.__file__ == os.path.join(HERE, "pct_core.py") and C.__file__ == os.path.join(PM, "pcm_core.py")
fails = []
def ok(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {note}"); (cond) or fails.append(name)
torch.manual_seed(0); B = 16; tau = .07
# the original local / global path is not overridden or altered
ok("no local-loss override on the class", "_loss_cibhash_visual_per_codebook" not in Q.PCTLoss.__dict__ and Q.PCTLoss._loss_cibhash_visual_per_codebook is C.DNACodonHashLoss._loss_cibhash_visual_per_codebook)
src = open(os.path.join(HERE, "pct_core.py")).read(); ok("no slot_norm change, no heads, no VIB in the core code", "cibhash_ntxent_slot_norm =" not in src and "Heads(" not in src and "_vib(" not in src)
tr = open(os.path.join(OVL, "train_siglip2.py")).read(); ok("trainer overlay keeps aug0 and aug1", tr.count("cached_vt = batch['cached_visual_tokens_aug0']") == 1 and tr.count("cached_vg = batch['cached_visual_global_aug0']") == 1 and "cached_visual_tokens_aug1" in tr)
ok("trainer overlay has no optimizer hunk", "param_groups(model" not in tr and tr.count("optimizer = torch.optim.Adam(param_groups)") == 1)
base = open(os.path.join(WT, "train_siglip2.py")).read().split("\n"); ov = tr.split("\n"); ok("trainer overlay adds 3 lines and edits 3, nothing else", len(ov) - len(base) == 3, str(len(ov) - len(base)))
lo = open(os.path.join(OVL, "loss_siglip2.py")).read(); h = "loss_text_hash_ntxent_add = self._pcm_text(i_n, t_n, loss_text_hash_ntxent_add)"; ok("loss overlay: one replacing hunk after the old CE", lo.count(h) == 1 and lo.index("loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)") < lo.index(h) and len(lo.split("\n")) - len(open(os.path.join(WT, "loss_siglip2.py")).read().split("\n")) == 2)
# masks: filtered-empty row is unknown to every other image and keeps its own-caption positive
ip = np.array([0, 1, 2, 2, 3]); ix = np.array([0, 0, 1]); va = np.ones(4, bool); Tn = np.zeros((4, 4, 2), dtype=np.float32); Tn[:, :, 0] = 1.0; Tn[3, :, :] = [0.0, 1.0]; Tn[2, :, :] = [0.0, 1.0]
C.STATE.update(rel={"img": np.arange(4), "t_pos": np.full(4, .5), "t_neg": np.full(4, .5), "axes": [(ip, ix, va)] * 4}, T=Tn, pos2opt=np.arange(4), epoch=0, stats={}, capture=None, mode="p0", heads=None, a={"text": 1.0 / (2 * tau)})
pm, nm, vv = C.relation_masks([0, 1, 2, 3])[0]; ok("filtered-empty row: no cross-image P or N, caption still valid", not pm[2].any() and not pm[:, 2].any() and not nm[2].any() and not nm[:, 2].any() and bool(vv[2])); ok("other rows keep their relation", bool(pm[0, 1]) and bool(nm[0, 3]))
def masks():
    out = []
    for k in range(4):
        p = np.zeros((B, B), bool); n = np.zeros((B, B), bool); p[0, 1] = p[1, 0] = True
        for i in range(8):
            for j in range(8):
                if i != j and (i + j) % 3 == 0 and not p[i, j]:
                    n[i, j] = True
        v = np.ones(B, bool); out.append((p, n, v))
    return out
L = Q.PCTLoss.__new__(Q.PCTLoss); torch.nn.Module.__init__(L); L.text_hash_ntxent_temperature = tau; L._pct_masks = masks()
head = torch.nn.Linear(12, 12); raw = torch.randn(B, 4, 12); i_n = F.normalize(head(raw), dim=-1); t_n = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True)
def old_ce(i, t):
    lg = torch.einsum("bmd,cmd->mbc", i, t) / tau; y = torch.arange(B).unsqueeze(0).expand(4, B).reshape(-1); return 0.5 * (F.cross_entropy(lg.reshape(4 * B, B), y) + F.cross_entropy(lg.transpose(1, 2).reshape(4 * B, B), y))
ce = old_ce(i_n, t_n); d = tempfile.mkdtemp(); Q.CAL.update(gamma=None, path=os.path.join(d, "g.json"), record=None); r0 = (torch.get_rng_state().clone())
out = L._text_pairs(i_n, t_n, ce); rec = Q.CAL["record"]; g = Q.CAL["gamma"]
ok("gamma = old norm / new norm", abs(g - rec["old_norm"] / rec["new_norm_unscaled"]) < 1e-12, f"gamma {g:.4f}, unscaled ratio {rec['unscaled_ratio']:.3f}")
ok("post-scale ratio is 1", abs(rec["post_scale_ratio"] - 1) < 1e-5); ok("gamma file saved", json.load(open(Q.CAL["path"]))["gamma"] == g); ok("calibration leaves RNG, and parameter .grad, untouched", rec["rng_unchanged"] and torch.equal(r0, torch.get_rng_state()) and head.weight.grad is None)
ok("statistics counted once per slot, not twice", all(C.STATE["stats"]["0"]["text"][str(k)]["calls"] == 1 for k in range(1, 5)))
ok("output is gamma x BCE, old CE is not added", abs(float(out) - g * rec["new_bce_unscaled"]) < 1e-6)
# unknown rows carry no pull or push except their own-caption positive and the negatives listed
i2 = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); t2 = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); L._pct_masks = masks(); o2 = L._text_pairs(i2, t2, old_ce(i2, t2)); o2.backward()
ok("finite gradients on both sides", bool(torch.isfinite(i2.grad).all()) and bool(torch.isfinite(t2.grad).all()) and float(i2.grad.abs().max()) > 0)
ok("gamma stays fixed on later batches", Q.CAL["gamma"] == g)
pos = torch.zeros(B, B, dtype=torch.bool); neg = torch.zeros(B, B, dtype=torch.bool); pos[0, 0] = True; neg[1, 2] = True; u = F.normalize(torch.randn(B, 12), dim=-1).requires_grad_(True); v = F.normalize(torch.randn(B, 12), dim=-1); C.pair_loss(u, v, pos, neg, 7.14).backward()
ok("rows with only unknown pairs have zero gradient", float(u.grad[3:].abs().max()) == 0.0); ok("positive attracts, negative repels", float((u.grad[0] * (u[0] - v[0]).detach()).sum()) > 0 and float((u.grad[1] * (u[1] - v[2]).detach()).sum()) < 0)
# refusals: the guards can fail
def attempt(fn):
    try:
        fn(); return None
    except (RuntimeError, AssertionError) as e:
        return str(e)[:60]
Q.CAL.update(gamma=None, path=None, record=None); i3 = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); t3 = F.normalize(torch.randn(B, 4, 12), dim=-1); c3 = old_ce(i3, t3); b3 = (i3 ** 2).sum() * 0.0
ok("zero new-gradient norm stops the run", attempt(lambda: Q.calibrate(i3, t3, c3, b3)) is not None)
Q.CAL.update(gamma=None); big = c3 * 1000.0; bb = old_ce(i3, t3); ok("unscaled ratio outside [.1, 10] stops the run", attempt(lambda: Q.calibrate(i3, t3, bb, big)) is not None and Q.CAL["gamma"] is None)
Q.CAL.update(gamma=None, path=os.path.join(d, "g.json")); ok("an existing gamma file stops the run", attempt(lambda: Q.calibrate(i3, t3, old_ce(i3, t3), old_ce(i3, t3))) is not None)
print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
