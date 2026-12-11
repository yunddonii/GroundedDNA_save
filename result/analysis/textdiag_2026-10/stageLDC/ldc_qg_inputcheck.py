"""(2026-12-01, supervision f6 item 2) input check of LDC_QG_20261201.json WITHOUT recomputing it: for every code file of every
dataset (ours and baselines, as listed in the JSON's computation), the canonical IDs (path relative to images/) are unique, query and
gallery are disjoint, the order equals the dataset's reference file, and q_labels / g_labels equal the reference; every denominator
used (pairs, disjoint, shared) is positive. Usage: ldc_qg_inputcheck.py LDC_QG_20261201.json OUT.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ldc import OURS, BASE, METHODS, sha  # noqa: E402
r = json.load(open(sys.argv[1])); out = {"pass": True, "datasets": {}}
cid = lambda x: [str(t).split("/images/", 1)[1] for t in x]
for ds in ("coco", "nus", "flickr"):
    files = [os.path.join(OURS, f"{a}_{ds}_s{s}.npz") for a, ss in (("CURRENT", (42, 43, 44)), ("CPD", (42,)), ("OFF", (42, 43, 44))) for s in ss]
    files += [os.path.join(BASE[ds], f"{m}_estar.npz") for m in METHODS]
    ref = np.load(files[0]); rq, rg = cid(ref["q_paths"]), cid(ref["g_paths"]); d = {"files": len(files), "problems": []}
    if len(set(rq)) != len(rq) or len(set(rg)) != len(rg):
        d["problems"].append("duplicate canonical IDs in the reference")
    if set(rq) & set(rg):
        d["problems"].append("query and gallery overlap")
    for f in files:
        z = np.load(f)
        if cid(z["q_paths"]) != rq or cid(z["g_paths"]) != rg:
            d["problems"].append(f"{os.path.basename(f)}: canonical IDs / order differ")
        if not ((z["q_labels"] == ref["q_labels"]).all() and (z["g_labels"] == ref["g_labels"]).all()):
            d["problems"].append(f"{os.path.basename(f)}: labels differ")
    for k, v in r[ds].items():
        if min(v["pairs"], v["pairs_disjoint"], v["pairs_shared"]) <= 0:
            d["problems"].append(f"{k}: a zero denominator")
    d["pass"] = not d["problems"]; out["pass"] &= d["pass"]; out["datasets"][ds] = d
json.dump(out, open(sys.argv[2], "x"), indent=1); print(json.dumps(out))
