"""(2026-12-01, supervision f6 item 2) input check of the VIZ readings WITHOUT recomputing them: every code file indexed with the
s42 reference axes (CURRENT / OFF s42-44 in p6_compare / p6_fixed; the fig-3 baselines) has the same canonical query / gallery IDs
in the same order and the same labels as CURRENT_<ds>_s42; IDs unique, query and gallery disjoint; and in p6_fixed_denominator.json
yes + no + unknown = 6 x n_queries with lower / upper / coverage arithmetic. Usage: viz_inputcheck.py OUT.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figs as F  # noqa: E402
cid = lambda x: [str(t).split("/images/", 1)[1] for t in x]
out = {"pass": True}
for ds in ("coco", "nus"):
    ref = np.load(os.path.join(F.CODES, f"CURRENT_{ds}_s42.npz")); rq, rg = cid(ref["q_paths"]), cid(ref["g_paths"]); probs = []
    if len(set(rq)) != len(rq) or len(set(rg)) != len(rg) or set(rq) & set(rg):
        probs.append("reference IDs not unique / overlap")
    files = [os.path.join(F.CODES, f"{a}_{ds}_s{s}.npz") for a in ("CURRENT", "OFF") for s in (42, 43, 44)] + [F.BASEL[ds][0]]
    for f in files:
        z = np.load(f)
        if cid(z["q_paths"]) != rq or cid(z["g_paths"]) != rg:
            probs.append(f"{os.path.basename(f)}: IDs / order differ")
        if not ((z["q_labels"] == ref["q_labels"]).all() and (z["g_labels"] == ref["g_labels"]).all()):
            probs.append(f"{os.path.basename(f)}: labels differ")
    out[ds] = {"files": len(files), "problems": probs}; out["pass"] &= not probs
p6 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_20261130", "p6_fixed_denominator.json"))); bad = []
for k, r in p6.items():
    for nm, v in r.items():
        n = 6 * v["n_queries"]
        if v["yes"] + v["no"] + v["unknown"] != n or abs(v["lower"] - round(v["yes"] / n, 4)) > 1e-9 or abs(v["upper"] - round((v["yes"] + v["unknown"]) / n, 4)) > 1e-9 \
                or abs(v["coverage"] - round((v["yes"] + v["no"]) / n, 4)) > 1e-9:
            bad.append(f"{k}/{nm}")
out["p6_fixed_rows_checked"] = sum(len(r) for r in p6.values()); out["p6_fixed_bad"] = bad; out["pass"] &= not bad
json.dump(out, open(sys.argv[1], "x"), indent=1); print(json.dumps(out))
