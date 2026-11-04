"""Exhaustive check of the SIB negative mask on the saved opt-train graphs (2026-11-03; decision_ia_completed_sib_review_20261103).
Every unordered valid opt pair per axis. Compares:
  CUR    = the running rule: cos_rt <= torch.quantile(knots, .5), with cos_rt from the L2-renormalised float32 features (runtime);
  RIGHT  = the directed rule F_right(cos_rt) <= .5 (F_right(c) = #knots <= c / len(knots)) on the same runtime cosines;
  FITCUR = the running rule on the fit-space cosines (float16 -> float32, not renormalised, the space the knots were computed in).
Reports per axis: pairs, CUR negatives, |CUR xor RIGHT|, |CUR xor FITCUR|, identical-caption pairs (cos_rt >= .99995) and how many of them
each rule marks negative, positive edges marked negative under each rule, max |cos_rt - cos_fit|."""
import json, sys
import numpy as np, torch
import torch.nn.functional as F

out = {}
for ds in ("coco", "nus", "flickr25k"):
    z = np.load(f"stageSIB/graph/graph_{ds}_s42.npz"); feat, valid, opt = z["feat"], z["valid"], z["opt"]
    edges, eax = z["edges"], z["edge_axis"]; res = {}
    for m in range(4):
        rows = opt[valid[opt, m]]; n = len(rows)
        Xf = torch.from_numpy(feat[rows, m].astype(np.float32)); Xr = F.normalize(Xf, dim=-1)
        knots = torch.from_numpy(z[f"knots_{m}"]).double(); L = len(knots); c50 = float(torch.quantile(knots.float(), 0.5))
        kk = knots.numpy()
        pos = {(int(u), int(v)) for (u, v), a in zip(edges, eax) if a == m}
        pidx = {int(r): k for k, r in enumerate(rows)}
        P = torch.zeros(n, n, dtype=torch.bool)
        for u, v in pos:
            P[pidx[u], pidx[v]] = True; P[pidx[v], pidx[u]] = True
        c = dict(pairs=0, cur_neg=0, cur_xor_right=0, cur_xor_fitcur=0, right_xor_fitright=0, ident=0, ident_cur_neg=0, ident_right_neg=0,
                 pos_cur_neg=0, pos_right_neg=0, max_abs_cos_rt_minus_fit=0.0, ties_at_cut=0)
        for s0 in range(0, n, 1024):
            cr = (Xr[s0:s0 + 1024] @ Xr.T).double(); cf = (Xf[s0:s0 + 1024] @ Xf.T).double()
            iu = torch.arange(n)[None, :] > torch.arange(s0, s0 + cr.shape[0])[:, None]
            cur = cr <= c50
            fr = torch.from_numpy(np.searchsorted(kk, cr.numpy(), side="right") / L); right = fr <= 0.5
            frf = torch.from_numpy(np.searchsorted(kk, cf.numpy(), side="right") / L); fitright = frf <= 0.5
            fitcur = cf <= c50
            ident = cr >= 0.99995; Pp = P[s0:s0 + 1024]
            c["pairs"] += int(iu.sum()); c["cur_neg"] += int((cur & iu).sum())
            c["cur_xor_right"] += int(((cur ^ right) & iu).sum()); c["cur_xor_fitcur"] += int(((cur ^ fitcur) & iu).sum())
            c["right_xor_fitright"] += int(((right ^ fitright) & iu).sum())
            c["ident"] += int((ident & iu).sum()); c["ident_cur_neg"] += int((ident & cur & iu).sum()); c["ident_right_neg"] += int((ident & right & iu).sum())
            c["pos_cur_neg"] += int((Pp & cur & iu).sum()); c["pos_right_neg"] += int((Pp & right & iu).sum())
            c["max_abs_cos_rt_minus_fit"] = max(c["max_abs_cos_rt_minus_fit"], float(((cr - cf).abs() * iu).max()))
            c["ties_at_cut"] += int(((cr == c50) & iu).sum())
        c.update(n=n, c50=c50, knot_mid=[float(kk[L // 2 - 1]), float(kk[L // 2])], knots_equal_to_1=int((kk >= 0.99995).sum()))
        res[m] = c
    out[ds] = res
    print(ds, json.dumps(res), flush=True)
json.dump(out, open("stageSIB/smoke/check_negmask.json", "w"), indent=1)
