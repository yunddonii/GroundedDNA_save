"""(2026-12-01, supervision 1f item 3) top-6 of every fig-1 row with the denominator FIXED at 6, over ALL eligible queries (make_figs
eligibility; queries whose own element for the row's axis is unobserved are counted, all their items being 'unknown'):
yes / no / unknown counts, lower = yes / 6, upper = (yes + unknown) / 6, coverage = judged / 6. Same ranking and tie rule as
p6_compare.py (per-dataset tie permutation, seed 20261130). The earlier p6 numbers = precision among JUDGED top-6 items (variable
denominator, queries with no judged item dropped); they are kept under that name. CURRENT and text-OFF, seeds 42 / 43 / 44."""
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
            z = np.load(os.path.join(F.CODES, f"{arm}_{ds}_s{sd}.npz")); r = {}
            for nm, s, a in rows:
                Y = N = U = 0; judged_q = 0
                for qi in elig:
                    qc = z["q_dna"][qi] if s is None else z["q_slot"][qi, s]; gc = z["g_dna"] if s is None else z["g_slot"][:, s]
                    top, _ = F.ranked(qc, gc, pr, 6); v = F.relevant(AXS[a], qi, top)
                    Y += sum(x is True for x in v); N += sum(x is False for x in v); U += sum(x is None for x in v); judged_q += any(x is not None for x in v)
                n = 6 * len(elig)
                r[nm] = {"n_queries": int(len(elig)), "queries_with_a_judged_item": int(judged_q), "yes": Y, "no": N, "unknown": U,
                         "lower": round(Y / n, 4), "upper": round((Y + U) / n, 4), "coverage": round((Y + N) / n, 4),
                         "precision_among_judged": round(Y / max(Y + N, 1), 4)}
            out[f"{ds}/{arm}_s{sd}"] = r
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_20261130", "p6_fixed_denominator.json"), "x"), indent=1)
for k, r in out.items():
    print(k, {nm: (v["lower"], v["upper"], v["coverage"]) for nm, v in r.items()})
