"""(2026-12-01 late, user follow-up to B: why is CURRENT below some baselines?) CPU diagnostic on the FROZEN run1 inputs (manifest,
spec, codes); no judge call. The object atom is decided by COCO instance labels, so it can be read for ANY ranking.
Per model: (1) object-atom rate in the official top-10 (cross-check with FGR_ATOMS); (2) tie structure of the official ranking:
distance at rank 10, items strictly inside, boundary tie-group size, share of top-10 places filled by the fixed tie permutation,
exact-code matches, unique-code share of the gallery. (3) DIAGNOSTIC ONLY, CURRENT/OFF/CPD: the object-atom rate when the ranking
uses only some slots (global+slot1; slot1; all but slot2) -- a different retrieval rule, NOT a same-evaluation comparison with the
baselines (they have no slots). Usage: fgr_why.py MANIFEST OUT.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fgr_core as C  # noqa: E402

man = json.load(open(sys.argv[1])); spec, codes, _ = C.load_inputs(man); K = int(spec["K"])
perm = C.tie_permutation(len(next(iter(codes.values()))["g"]), int(spec["tie_policy"]["seed"]))
# gallery labels (identical gallery order for every model, checked by load_inputs)
z0 = np.load(man["models"]["CURRENT_s42"]["codes"]); gl = z0["g_labels"].astype(bool)
SUBSETS = {"global+slot1": list(range(0, 6)), "slot1": list(range(3, 6)), "all_but_slot2": [i for i in range(15) if i not in (6, 7, 8)]}
out = {}
for name, z in codes.items():
    r = {"obj": {"OA": [], "OS": []}, "d10": [], "inside": [], "tie_group": [], "perm_share": [], "exact": []}
    sub = {k: {"OA": [], "OS": []} for k in SUBSETS} if name.split("_")[0] in ("CURRENT", "OFF", "CPD") else None
    for cid, cond in spec["conditions"].items():
        qi = z["q"].index(cond["query_image"]); lab = int(cond["target_label_index"])
        order, d = C.hamming_rank(z["q_dna"][qi], z["g_dna"], perm); top = order[:K]
        r["obj"][cond["type"]].append(float(gl[top, lab].mean()))
        kth = d[order[K - 1]]; inside = int((d < kth).sum()); grp = int((d == kth).sum())
        r["d10"].append(int(kth)); r["inside"].append(inside); r["tie_group"].append(grp)
        r["perm_share"].append((K - inside) / K if grp > (K - inside) else 0.0); r["exact"].append(int((d == 0).sum()))
        if sub is not None:
            for k, cols in SUBSETS.items():
                o2, _ = C.hamming_rank(z["q_dna"][qi][cols], z["g_dna"][:, cols], perm)
                sub[k][cond["type"]].append(float(gl[o2[:K], lab].mean()))
    g = np.asarray(z["g_dna"]); uniq = len({tuple(x) for x in g.tolist()}) / len(g)
    out[name] = {"obj_OA": round(float(np.mean(r["obj"]["OA"])), 3), "obj_OS": round(float(np.mean(r["obj"]["OS"])), 3),
                 "mean_d10": round(float(np.mean(r["d10"])), 2), "mean_inside": round(float(np.mean(r["inside"])), 2),
                 "median_tie_group": float(np.median(r["tie_group"])), "mean_perm_share": round(float(np.mean(r["perm_share"])), 3),
                 "mean_exact": round(float(np.mean(r["exact"])), 2), "gallery_unique_share": round(uniq, 3)}
    if sub is not None:
        out[name]["diag_subset_obj"] = {k: {t: round(float(np.mean(v[t])), 3) for t in ("OA", "OS")} for k, v in sub.items()}
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(sys.argv[2], "x"), indent=1)
