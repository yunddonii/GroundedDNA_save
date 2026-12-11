"""U2 design input (2026-11-13, supervision audit_v7_u2_design_20261113 section 2): rank and spectrum of the caption centroid matrices E_m.
CPU only, caption features of opt_train rows only (the same rows and k-means routine as step 0); no model, no image tensor, no checkpoint.
If rank(E_m) = 64 (< 512), C_m = E_m W_m with a free W_m can equal any 64 x 768 codebook, so a fixed E_m alone is no constraint.
Output: out/u2_E_rank_20261113.json"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from g0_route import skmeans                                 # noqa: E402  same seeding / Lloyd routine as step 0 (kept as run)

C = "/home/yschoi/gdna_cache_dense/"
DS = {"coco": "mscoco_clip_tokens_s1_v6c1f", "nus": "nuswide_clip_tokens_s1_v6f", "flickr": "flickr25k_clip_tokens_s1_v6f"}
out = {}
for ds, c in DS.items():
    d = os.path.join(C, c); optr = np.sort(np.load(os.path.join(d, "opt_train_rows.npy"))); ht = np.load(os.path.join(d, "has_text.bool.npy"))
    oc = optr[ht[optr]]; Tc = torch.from_numpy(np.asarray(np.load(os.path.join(d, "text_part.f16.npy"), mmap_mode="r")[oc][:, 1:5], dtype=np.float32))
    tmean = Tc.mean(0); res = {"n_captions": int(len(oc))}; stack = {"raw": [], "c": []}
    for m in range(4):
        for sp, X in (("raw", F.normalize(Tc[:, m], dim=-1)), ("c", F.normalize(Tc[:, m] - tmean[m], dim=-1))):
            E = skmeans(X).double(); stack[sp].append(E)
            s = torch.linalg.svdvals(E); tol = s.max() * max(E.shape) * torch.finfo(torch.float64).eps
            p = (s ** 2) / (s ** 2).sum(); eff = float(torch.exp(-(p * p.clamp_min(1e-300).log()).sum()))
            G = E @ E.T; off = G[~torch.eye(64, dtype=torch.bool)]
            res[f"slot{m + 1}|{sp}"] = {"rank": int((s > tol).sum()), "sigma_max": round(float(s.max()), 4), "sigma_min": round(float(s.min()), 6),
                                        "condition": round(float(s.max() / s.min()), 2), "effective_rank_entropy": round(eff, 2),
                                        "pairwise_cos_mean": round(float(off.mean()), 4), "pairwise_cos_max": round(float(off.max()), 4)}
    for sp in ("raw", "c"):
        S = torch.cat(stack[sp]); s = torch.linalg.svdvals(S); tol = s.max() * max(S.shape) * torch.finfo(torch.float64).eps
        res[f"stacked_256|{sp}"] = {"rank": int((s > tol).sum()), "condition": round(float(s.max() / s.min()), 2)}
    out[ds] = res; print(ds, json.dumps(res), flush=True)
json.dump(out, open(os.path.join(HERE, "out", "u2_E_rank_20261113.json"), "w"), indent=1)
