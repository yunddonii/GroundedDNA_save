"""Do the current deployed codes already group images by the GT second object? For pairs of held-out COCO images that share the
GT second-object category but not the GT primary category, the per-slot lift P(same slot-m codon | pair) / P(same slot-m codon) and
R_m = log(lift_m / mean lift of the other local slots); reference rule: pairs sharing the GT primary category. Usage: --runs R42 R43 R44 --out"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD")
import seed_stability as SS  # noqa: E402  (imports the worktree model first)
ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
lab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gt_labels_val.json")))
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
res = {"runs": a.runs, "per_seed": []}
for run in a.runs:
    rows, cw, cd, _ = SS.codes_for(run, dev)
    N = len(rows); iu = np.triu_indices(N, 1)
    P = np.array([lab.get(str(r), {}).get("primary") or "" for r in rows], dtype=object)
    S = np.array([lab.get(str(r), {}).get("second") or "" for r in rows], dtype=object)
    same_p = (P[:, None] == P[None, :])[iu] & (P[iu[0]] != "")
    same_s = (S[:, None] == S[None, :])[iu] & (S[iu[0]] != "") & ~same_p
    codon = cd[:, :, 0] * 16 + cd[:, :, 1] * 4 + cd[:, :, 2]
    out = {"run": run, "pairs_second_excl_primary": int(same_s.sum()), "pairs_primary": int(same_p.sum())}
    for name, rule in (("second", same_s), ("primary", same_p)):
        for lev, X in (("codon", codon), ("codeword", cw)):
            lifts = []
            for m in range(1, 5):
                same = (X[:, m][:, None] == X[:, m][None, :])[iu]
                lifts.append(float(same[rule].mean() / max(same.mean(), 1e-9)))
            R = [float(np.log(lifts[k] / np.mean([lifts[j] for j in range(4) if j != k]))) for k in range(4)]
            out[f"{name}_{lev}_lift"] = [round(x, 3) for x in lifts]; out[f"{name}_{lev}_R"] = [round(x, 3) for x in R]
    res["per_seed"].append(out); print(json.dumps(out), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
