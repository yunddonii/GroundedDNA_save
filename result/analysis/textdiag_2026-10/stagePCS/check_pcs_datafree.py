"""PCS data-free check (2026-11-05; decision_pcm_completed_scale_followup_20261105 section 3). CPU, synthetic tensors, real loss methods through the overlay loss; no checkpoint, data file, trainer or model forward. Bounded: the two insertion sites, unchanged global and VIB terms, head RNG, one finite gradient, the ratio rule. Exit 0 only if every expectation holds."""
import copy, importlib.util, json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); WT = "/home/yschoi/gdna_textdiag"
for p in (WT, HERE, OVL):
    sys.path.insert(0, p)
import numpy as np, torch, torch.nn.functional as F
import pcm_core as C
assert C.__file__ == os.path.join(HERE, "pcm_core.py"), C.__file__
fails = []
def ok(name, cond, note=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name} {note}"); (cond) or fails.append(name)
B, M, D = 16, 5, 32; T = .3; a = 1.67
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
L = C.PCMLoss.__new__(C.PCMLoss); torch.nn.Module.__init__(L); L.cibhash_ntxent_slot_norm = "all"; L.cibhash_local_target = "instance"; L.text_hash_ntxent_temperature = .07
C.STATE.update(a={"local": a, "text": 7.14}, epoch=0, mode="p1", stats={}, capture=None, grad_ratio={})
args = types.SimpleNamespace(device="cpu", proj_lr=1e-3); model = types.SimpleNamespace(d_model=D)
r0 = torch.get_rng_state(); g = C.param_groups(model, args); ok("head creation leaves the CPU RNG equal", torch.equal(r0, torch.get_rng_state()))
torch.manual_seed(0); h = C.STATE["heads"]; torch.nn.init.normal_(h.local[0].weight, std=.001)      # non-uniform variance, so VIB and s are not trivial
v1 = torch.randn(B, M, D, requires_grad=True); v2 = torch.randn(B, M, D, requires_grad=True); i_n = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True); t_n = F.normalize(torch.randn(B, 4, 12), dim=-1).requires_grad_(True)
base = C.DNACodonHashLoss._loss_cibhash_visual_per_codebook; glob5, _ = base(copy.copy(L), v1, v2, T, local_target="none")
def local(gl):
    C.STATE["gamma"].update(local=gl, text=1.0); C.STATE["grad_ratio"] = {"local": 1}; L._pcm_masks = masks(); tot, _ = L._loss_cibhash_visual_per_codebook(v1, v2, T); return tot
def vib_local():
    s = 0.0
    for k in range(4):
        mu = F.normalize(v1[:, k + 1, :], dim=-1, eps=1e-8); s = s + C.BETA * C._vib(mu, C._logvar(h.local[k], mu))
    return s / 5.0
t1, t0, tg = float(local(1.0)), float(local(0.0)), float(local(.25)); g5, vl = float(glob5), float(vib_local())
ok("gamma_local 0 leaves exactly global / 5 + VIB / 5", abs(t0 - g5 - vl) < 1e-6, f"{t0:.6f} vs {g5 + vl:.6f}")
ok("gamma_local scales only the BCE", abs((tg - t0) - .25 * (t1 - t0)) < 1e-6, f"{tg - t0:.6f} vs {.25 * (t1 - t0):.6f}")
ok("mutant: the check would catch a scaled VIB (its error .75 VIB is far above the tolerance)", abs(.75 * vl) > 1e-5, f"VIB share {vl:.2e}")
def text(gt):
    C.STATE["gamma"].update(local=1.0, text=gt); C.STATE["grad_ratio"] = {"text": 1}; L._pcm_masks = masks(); return L._text_pairs(i_n, t_n)
vt = float(sum(C.BETA * (C._vib(i_n[:, k], C._logvar(h.img[k], i_n[:, k])) + C._vib(t_n[:, k], C._logvar(h.txt[k], t_n[:, k]))) for k in range(4)) / 4.0)
x1, x0, xg = float(text(1.0)), float(text(0.0)), float(text(.25))
ok("gamma_text 0 leaves exactly the VIB mean", abs(x0 - vt) < 1e-6, f"{x0:.6f} vs {vt:.6f}"); ok("gamma_text scales only the BCE", abs((xg - x0) - .25 * (x1 - x0)) < 1e-6)
# the prescribed rule on the same inputs: gamma = 1 / R gives a ratio of about 1 on both paths
def ratios(gl, gt):
    C.STATE["gamma"].update(local=gl, text=gt); C.STATE["grad_ratio"] = {}; L._pcm_masks = masks(); tot, _ = L._loss_cibhash_visual_per_codebook(v1, v2, T); L._pcm_masks = masks(); tx = L._text_pairs(i_n, t_n); return dict(C.STATE["grad_ratio"]), tot, tx
rr, _, _ = ratios(1.0, 1.0); Rl, Rt = rr["local"]["ratio"], rr["text"]["ratio"]; r2, tot, tx = ratios(1.0 / Rl, 1.0 / Rt)
ok("first-batch ratio is about 1 after gamma = 1 / R", .95 <= r2["local"]["ratio"] <= 1.05 and .95 <= r2["text"]["ratio"] <= 1.05, f"R {Rl:.2f}, {Rt:.2f} -> {r2['local']['ratio']:.4f}, {r2['text']['ratio']:.4f}")
ok("old gradient unchanged by gamma", abs(r2["local"]["old"] - rr["local"]["old"]) < 1e-9 and abs(r2["text"]["old"] - rr["text"]["old"]) < 1e-9)
opt = torch.optim.Adam(g); bb = h.local[0].bias.detach().clone(); opt.zero_grad(); (tot + tx).backward()
ok("one finite gradient on tokens, codons and heads", all(bool(torch.isfinite(p).all()) for p in (v1.grad, i_n.grad, t_n.grad, h.local[0].bias.grad))); opt.step(); ok("heads update through the optimizer", float((h.local[0].bias - bb).abs().max()) > 0)
ok("no second-view local gradient", float(v2.grad[:, 1:].abs().max()) == 0.0); ok("second-view global gradient exists", float(v2.grad[:, 0].abs().max()) > 0)
# coefficients and files
G = json.load(open(os.path.join(HERE, "gamma.json")))["table"]; ok("gamma = 1 / R exactly, all datasets and paths", all(1.0 / v["R_local"] == v["gamma_local"] and 1.0 / v["R_text"] == v["gamma_text"] for v in G.values()) and sorted(G) == ["Flickr25k", "MSCOCO", "NUSWIDE"])
PM = os.path.join(os.path.dirname(HERE), "stagePCM"); dg = lambda p: open(p, "rb").read()
ok("overlays byte-identical to stagePCM", dg(os.path.join(OVL, "train_siglip2.py")) == dg(os.path.join(PM, "overlay", "train_siglip2.py")) and dg(os.path.join(OVL, "loss_siglip2.py")) == dg(os.path.join(PM, "overlay", "loss_siglip2.py")))
a_ = dg(os.path.join(PM, "pcm_core.py")).decode().split("\n"); b_ = dg(os.path.join(HERE, "pcm_core.py")).decode().split("\n"); ok("core differs from stagePCM in 5 lines only", len(a_) == len(b_) and sum(x != y for x, y in zip(a_, b_)) == 5, str(sum(x != y for x, y in zip(a_, b_))))
for n in ("td1_coco_V6c1fK64apG0PSLT10W15PCS1_N44_s42", "td1_nus_V6fK64apG0PSPCS1_N9_s42", "td1_flickr_V6fK64apG0PSPCS1_N9_s42"):
    ok(f"command is p1 through pcs_entry: {n[:30]}", "pcs_entry.py --mode p1 " in open(os.path.join(HERE, "cmds", n + ".cmd")).read())
print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
