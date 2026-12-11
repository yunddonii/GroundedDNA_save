import importlib.util, os, sys, math, json
import torch
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLRM"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "check_lrm.py"))
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
G = c.G
P = {"coco": 44, "nus": 9, "flickr": 9}

def stats(run, ep):
    f = os.path.join(run, "epoch_ckpt", f"e{ep:03d}", "model_state_dict.pth")
    sd = torch.load(f, map_location="cpu", weights_only=True)
    cs = sd["quantizer.cluster_size"].double()
    am = sd["quantizer.active_mask"]
    H, ppl, mx = [], [], []
    for m in range(cs.shape[0]):
        x = cs[m][am[m]].clamp_min(0)
        p = x / x.sum()
        h = float(-(p * (p + 1e-30).log()).sum())
        H.append(h / math.log(p.numel())); ppl.append(math.exp(h)); mx.append(float(p.max() * p.numel()))
    return sum(H) / len(H), sum(ppl) / len(ppl), max(mx), int(am.sum())

out = {}
for name, eps in (("P", P), ("L", {d: 59 for d in P})):
    for ds in P:
        rows = []
        for s in G.SEEDS:
            b = stats(c.curb_dir(ds, s), eps[ds])
            a = stats(c.run_dirs(ds, G.arm_tag(ds, "BU0", s))[0][0], eps[ds])
            rows.append((s, b, a))
        mb = [sum(r[1][i] for r in rows) / 3 for i in range(3)]
        ma = [sum(r[2][i] for r in rows) / 3 for i in range(3)]
        print(f"{name} {ds:6s} e{eps[ds]:03d} | CUR-B normH {mb[0]:.4f} ppl {mb[1]:.1f} maxratio {mb[2]:.2f} | BU0 normH {ma[0]:.4f} ppl {ma[1]:.1f} maxratio {ma[2]:.2f} | dH s42/43/44 "
              + "/".join(f"{r[2][0]-r[1][0]:+.4f}" for r in rows) + f" | active {rows[0][1][3]}/{rows[0][2][3]}")
