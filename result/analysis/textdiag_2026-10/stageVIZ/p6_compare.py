"""(2026-11-30, item 4 context) mean P@6 per figure-1 row over ALL eligible queries, same rules as make_figs.py (same eligibility,
same fixed tie permutation seed), for CURRENT s42/s43/s44 and text-OFF s42/s43/s44 (stored SR attempt-2 validation codes). Output JSON."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figs as F  # noqa: E402
out = {}
for ds in ("coco", "nus"):
    z0 = np.load(os.path.join(F.CODES, f"CURRENT_{ds}_s42.npz")); AXS = F.axes_for(ds, z0)
    rng = np.random.default_rng(F.SEED); NG = len(z0["g_paths"]); pr = np.empty(NG, int); pr[rng.permutation(NG)] = np.arange(NG)
    elig = (np.flatnonzero(AXS["O"][0].any(1) & AXS["A"][0].any(1) & AXS["L"][0].any(1)) if ds == "coco"
            else np.flatnonzero(AXS["object"][0].any(1) & AXS["scene"][0].any(1)))
    rows = [("full", None, "labels")] + [(nm, s, a) for s, nm, a in F.SLOTS[ds] if a]
    for arm in ("CURRENT", "OFF"):
        for sd in (42, 43, 44):
            z = np.load(os.path.join(F.CODES, f"{arm}_{ds}_s{sd}.npz")); assert (z["g_paths"] == z0["g_paths"]).all() and (z["q_paths"] == z0["q_paths"]).all()
            r = {}
            for nm, s, a in rows:
                ps = []
                for qi in elig:
                    qc = z["q_dna"][qi] if s is None else z["q_slot"][qi, s]; gc = z["g_dna"] if s is None else z["g_slot"][:, s]
                    top, _ = F.ranked(qc, gc, pr, 6); v = [x for x in F.relevant(AXS[a], qi, top) if x is not None]
                    if v: ps.append(np.mean(v))
                r[nm] = round(float(np.mean(ps)), 4)
            out[f"{ds}/{arm}_s{sd}"] = r; print(ds, arm, sd, r, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_20261130", "p6_current_vs_off.json"), "x"), indent=1)
