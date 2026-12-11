"""PCM data-free check (2026-11-05; pcmepp_adaptation_review_20261105 section F). CPU, synthetic tensors, the real DNACodonHashLoss methods through the overlay loss; no checkpoint, data file, trainer or model forward. Exit 0 only if every expectation holds."""
import copy, hashlib, math, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); WT = "/home/yschoi/gdna_textdiag"
for p in (WT, HERE, OVL):
    sys.path.insert(0, p)
import numpy as np, torch, torch.nn.functional as F
import pcm_core as C
fails = []
def ok(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {note}"); (cond) or fails.append(name)
torch.manual_seed(0); B, M, D = 16, 5, 32; a = 1.67
L = C.PCMLoss.__new__(C.PCMLoss); torch.nn.Module.__init__(L); L.cibhash_ntxent_slot_norm = "all"; L.cibhash_local_target = "instance"
C.STATE.update(a={"local": a, "text": 7.14}, epoch=0, mode="p0", heads=None, stats={}, capture=None)
def masks():
    out = []
    for k in range(4):
        pos = np.zeros((B, B), bool); neg = np.zeros((B, B), bool); pos[0, 1] = pos[1, 0] = True; pos[2, 3] = pos[3, 2] = True
        for i in range(B):
            for j in range(B):
                if i != j and (i + j) % 3 == 0 and not pos[i, j]:
                    neg[i, j] = True
        out.append((pos, neg, np.ones(B, bool)))
    return out
v1 = torch.randn(B, M, D, requires_grad=True); v2 = torch.randn(B, M, D, requires_grad=True); L._pcm_masks = masks(); T = .3
base = C.DNACodonHashLoss._loss_cibhash_visual_per_codebook
tot, _ = L._loss_cibhash_visual_per_codebook(v1, v2, T); tot.backward()
ok("no second-view local gradient", float(v2.grad[:, 1:].abs().max()) == 0.0); ok("second-view global gradient exists", float(v2.grad[:, 0].abs().max()) > 0); ok("first-view local gradient exists", float(v1.grad[:, 1:].abs().max()) > 0)
# 5-slot share: slot 0 keeps 1 / 5, never weight 1
L2 = copy.copy(L); g5, _ = base(L2, v1.detach(), v2.detach(), T, local_target="none"); L3 = copy.copy(L); L3.cibhash_ntxent_slot_norm = "computed"; g1, _ = base(L3, v1.detach(), v2.detach(), T, local_target="none")
ok("slot 0 share is 1 / 5 with slot_norm all", abs(float(g5) * 5 - float(g1)) < 1e-5, f"{float(g5):.4f} x 5 vs {float(g1):.4f}")
C.STATE["capture"] = []; tot, _ = L._loss_cibhash_visual_per_codebook(v1, v2, T); terms = [c["term"] for c in C.STATE["capture"] if c["path"] == "local"]; C.STATE["capture"] = None
ok("total = slot 0 / 5 + sum of local terms / 5", abs(float(tot) - float(g5) - float(sum(terms)) / 5) < 1e-5)
# unknown pairs: zero gradient; attraction on positives, repulsion on negatives
u = F.normalize(torch.randn(B, D), dim=-1).requires_grad_(True); pos = torch.zeros(B, B, dtype=torch.bool); neg = torch.zeros(B, B, dtype=torch.bool); pos[0, 1] = pos[1, 0] = True; neg[2, 3] = neg[3, 2] = True
C.pair_loss(u, u, pos, neg, a).backward()
ok("rows with only unknown pairs have zero gradient", float(u.grad[4:].abs().max()) == 0.0)
ok("positive pair attracts", float((u.grad[0] * (u[0] - u[1]).detach()).sum()) > 0); ok("negative pair repels", float((u.grad[2] * (u[2] - u[3]).detach()).sum()) < 0)
# solved shift: sum p = sum y; deterministic; no RNG
d = torch.rand(200) * 4; y = (torch.rand(200) < .1).double(); r0 = torch.get_rng_state(); b1 = C.solve_b(d, y, a); b2 = C.solve_b(d, y, a)
ok("sum p = sum y", abs(float(torch.sigmoid(b1 - a * d.double()).sum() - y.sum())) < 1e-6); ok("deterministic, RNG untouched", b1 == b2 and torch.equal(r0, torch.get_rng_state()))
# no positive or no negative: zero term, counted, graph kept
st = {"skipped": 0}; z = C.pair_loss(u, u, torch.zeros(B, B, dtype=torch.bool), neg, a, stat=st); ok("no positive: zero term, counted", float(z) == 0.0 and st["skipped"] == 1 and z.requires_grad)
# text path: own caption positive; no transpose double count; replacing, not adding; mean over 4
i_n = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); t_n = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); L._pcm_masks = masks(); C.STATE["capture"] = []
tx = L._text_pairs(i_n, t_n); ts = [c["term"] for c in C.STATE["capture"] if c["path"] == "text"]; C.STATE["capture"] = None; ok("text = mean of 4 slot terms", abs(float(tx) - float(sum(ts)) / 4) < 1e-6)
m0 = masks()[0]; p = torch.from_numpy(m0[0]) | torch.eye(B, dtype=torch.bool); one = C.pair_loss(i_n[:, 0], t_n[:, 0], p, torch.from_numpy(m0[1]), 7.14); ok("each pair counted once", abs(float(one) - float(ts[0])) < 1e-6)
tx.backward(); ok("text gradient reaches both sides", float(i_n.grad.abs().max()) > 0 and float(t_n.grad.abs().max()) > 0)
src = open(os.path.join(OVL, "loss_siglip2.py")).read(); h = "loss_text_hash_ntxent_add = self._pcm_text(i_n, t_n)"; ok("overlay replaces the old CE under the gate", src.count(h) == 1 and src.index("loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)") < src.index(h))
tr = open(os.path.join(OVL, "train_siglip2.py")).read(); ok("overlay first forward clean; no aug0 assignment left", tr.count("cached_vt = batch['cached_visual_tokens_raw']") == 1 and tr.count("cached_vt = batch['cached_visual_tokens_aug0']") == 0)
ok("head group added before Adam, Adam before the scheduler", tr.index("_PCM.param_groups(model, args)") < tr.index("torch.optim.Adam(param_groups)") < tr.index("lr_scheduler.CosineAnnealingLR"))
# p1: heads train, scale at start, finite, deployment state unaffected, gradient through the optimizer
args = types.SimpleNamespace(device="cpu", proj_lr=1e-3); model = types.SimpleNamespace(d_model=D); C.STATE["mode"] = "p1"; r_a = torch.get_rng_state(); g = C.param_groups(model, args); h = C.STATE["heads"]
ok("head creation through param_groups leaves the CPU RNG equal", torch.equal(r_a, torch.get_rng_state()))
r_b = torch.get_rng_state(); C.Heads(D); ok("mutant: Heads without the fork moves the RNG", not torch.equal(r_b, torch.get_rng_state()))
opt = torch.optim.Adam(g); before = h.local[0].weight.detach().clone(); bb = h.local[0].bias.detach().clone()
mu = F.normalize(torch.randn(B, D), dim=-1); lv = C._logvar(h.local[0], mu); s = lv.exp().sum(-1); ok("s_i + s_j = S0 at start", abs(float(2 * s.mean()) - C.S0) < 1e-6, f"{float(2 * s.mean()):.4f}")
v1 = torch.randn(B, M, D, requires_grad=True); L._pcm_masks = masks(); tot, _ = L._loss_cibhash_visual_per_codebook(v1, v2.detach(), T); opt.zero_grad(); tot.backward(); opt.step()
ok("p1 heads update through the optimizer", float((h.local[0].bias - bb).abs().max()) > 0 or float((h.local[0].weight - before).abs().max()) > 0)
mu2 = F.normalize(torch.randn(B, D), dim=-1).requires_grad_(True); C._logvar(h.local[0], mu2).sum().backward(); ok("p1 head input is detached", mu2.grad is None and all(p.grad is not None for p in h.local[0].parameters()))
big = torch.ones(2, D) * 1e6; ok("log-variance clamp keeps exp finite", bool(torch.isfinite(C._logvar(h.local[0], big).exp().sum())))
# sigma moves the force as derived: more variance, stronger pull on a positive, weaker push on a negative
def force(cos, s, positive):
    th = math.acos(cos); m1 = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True); m2 = torch.tensor([[math.cos(th), math.sin(th)], [0., 1.]]); P = torch.tensor([[positive, False], [False, False]]); N = torch.tensor([[not positive, False], [False, False]])
    d = ((m1[0] - m2[0]) ** 2).sum() + s; l = torch.tensor(5.) - 5. * d; (F.softplus(l) - float(positive) * l).backward(); return float(m1.grad[0].norm())
ok("variance strengthens positive pull", force(.7, 1., True) > force(.7, 0., True)); ok("variance weakens negative push", force(.7, 1., False) < force(.7, 0., False))
# the first-batch gradient ratio is report-only: it changes neither the loss value nor the RNG
C.STATE["mode"] = "p0"; C.STATE["heads"] = None; C.STATE["grad_ratio"] = {}; r1 = torch.get_rng_state(); v3 = v1.detach().clone().requires_grad_(True); L._pcm_masks = masks(); a1, _ = L._loss_cibhash_visual_per_codebook(v3, v2.detach(), T); ok("gradient ratio recorded once", "local" in C.STATE["grad_ratio"], str({k: round(x, 3) for k, x in C.STATE["grad_ratio"]["local"].items()})); L._pcm_masks = masks(); a2, _ = L._loss_cibhash_visual_per_codebook(v3, v2.detach(), T); ok("ratio changes neither loss nor RNG", abs(float(a1) - float(a2)) < 1e-7 and torch.equal(r1, torch.get_rng_state()))
# a valid caption whose filtered word set is empty: unknown to every other image, own-caption positive kept
ip = np.array([0, 1, 2, 2, 3]); ix = np.array([0, 0, 1]); va = np.ones(4, bool); Tn = np.zeros((4, 4, 2), dtype=np.float32); Tn[:, :, 0] = 1.0; Tn[3, :, :] = [0.0, 1.0]; Tn[2, :, :] = [0.0, 1.0]
sv = {k: C.STATE.get(k) for k in ("rel", "T", "pos2opt")}; C.STATE.update(rel={"img": np.arange(4), "t_pos": np.full(4, .5), "t_neg": np.full(4, .5), "axes": [(ip, ix, va)] * 4}, T=Tn, pos2opt=np.arange(4))
pm, nm, vv = C.relation_masks([0, 1, 2, 3])[0]
ok("empty-filter row: no cross-image positive or negative", not pm[2].any() and not pm[:, 2].any() and not nm[2].any() and not nm[:, 2].any(), f"low-cos pair (2, 0) would be negative without the rule")
ok("other rows keep their relation", bool(pm[0, 1]) and bool(nm[0, 3]) and bool(nm[3, 0])); ok("empty-filter row keeps a valid caption for the own-caption positive", bool(vv[2])); C.STATE.update(sv)
# mutation controls: the checks above can fail
y2 = (torch.rand(50) < .2).double(); d2 = torch.rand(50) * 4; ok("mutant: a wrong b breaks sum p = sum y", abs(float(torch.sigmoid(C.solve_b(d2, y2, a) + 1.0 - a * d2.double()).sum() - y2.sum())) > 1e-3)
L4 = copy.copy(L); L4.cibhash_ntxent_slot_norm = "computed"; C.STATE["mode"] = "p0"; C.STATE["heads"] = None; L4._pcm_masks = masks(); wrong, _ = L4._loss_cibhash_visual_per_codebook(v1.detach(), v2.detach(), T); L._pcm_masks = masks(); right, _ = L._loss_cibhash_visual_per_codebook(v1.detach(), v2.detach(), T); ok("mutant: slot_norm computed changes the total (global x 5)", abs(float(wrong) - float(right)) > 1e-3)
print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
