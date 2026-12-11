"""Addendum BP-REPROJ summary: per method x dataset, 3-seed mean +- SD of official-test BIO mAP@R under the old DP (= the recorded baseline
values, control) and under the adopted global-first rule, with our text-path values (NUS / Flickr ON; COCO sealed) under both rules."""
import json, glob, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(RA, "baseline_reproj"); T = os.path.join(os.path.dirname(RA), "stageT", "out")
rows = {}
for f in glob.glob(os.path.join(O, "u0_*.json")):
    d = json.load(open(f)); rows.setdefault((d["name"], d["dataset"]), []).append(d)
DS = ["Flickr25k", "NUSWIDE", "MSCOCO"]
L = ["# Addendum BP-REPROJ — 30-bit baselines re-projected with the adopted global-first rule (official test, BIO mAP@R, 3 seeds)", "",
     "old DP = recorded values (controls exact in every cell); global-first = same codes, adopted rule; Δ = global-first − old. Descriptive, no test.", "",
     "| method | " + " | ".join(f"{d} old DP | {d} global-first | {d} Δ" for d in DS) + " |", "|---" * (1 + 3 * len(DS)) + "|"]
out = {}; ctrl = []
for m in sorted({k[0] for k in rows}):
    cells = []
    for d in DS:
        r = rows.get((m, d), [])
        ctrl += [x["control_pre"] and x["control_post"] for x in r]
        if len(r) != 3:
            cells += ["—"] * 3; continue
        dp = np.array([x["dp_mAP_at_R"] for x in r]); gf = np.array([x["gf_mAP_at_R"] for x in r])
        out[f"{m}|{d}"] = {"dp_mean": dp.mean(), "dp_sd": dp.std(ddof=1), "gf_mean": gf.mean(), "gf_sd": gf.std(ddof=1), "delta": (gf - dp).mean()}
        cells += [f"{dp.mean():.4f} ± {dp.std(ddof=1):.4f}", f"{gf.mean():.4f} ± {gf.std(ddof=1):.4f}", f"{(gf - dp).mean():+.4f}"]
    L.append(f"| {m} | " + " | ".join(cells) + " |")
ours = {}
for ds, key in (("NUSWIDE", "nus"), ("Flickr25k", "flickr")):
    a = json.load(open(os.path.join(T, f"test_{key}_refit_v6base.json")))["summary"]["bio_mAP_at_R"]
    b = json.load(open(os.path.join(T, f"test_{key}_refit_v6base_gf.json")))["summary"]["bio_mAP_at_R"]
    ours[ds] = (a, b)
cells = []
for d in DS:
    if d in ours:
        a, b = ours[d]; cells += [f"{a['mean']:.4f} ± {a['sd']:.4f}", f"{b['mean']:.4f} ± {b['sd']:.4f}", f"{b['mean'] - a['mean']:+.4f}"]
    else:
        cells += ["sealed", "sealed", "—"]
L.append("| **text path (v6 base)** | " + " | ".join(cells) + " |")
L += ["", f"controls (raw and old-DP mAP@R reproduce the recorded values exactly): {sum(ctrl)} of {len(ctrl)} cells", ""]
for d in ("NUSWIDE", "Flickr25k"):
    best_dp = max((v["dp_mean"], k.split("|")[0]) for k, v in out.items() if k.endswith(d)); best_gf = max((v["gf_mean"], k.split("|")[0]) for k, v in out.items() if k.endswith(d))
    a, b = ours[d]
    L.append(f"- {d}: best baseline old DP {best_dp[1]} {best_dp[0]:.4f} (text path {a['mean']:.4f}, {a['mean'] - best_dp[0]:+.4f}); "
             f"global-first {best_gf[1]} {best_gf[0]:.4f} (text path {b['mean']:.4f}, {b['mean'] - best_gf[0]:+.4f})")
json.dump({"baselines": out, "ours": {k: {"old": v[0], "gf": v[1]} for k, v in ours.items()}}, open(os.path.join(RA, "summary_baseline_reproj.json"), "w"), indent=1, default=float)
open(os.path.join(RA, "SUMMARY_BASELINE_REPROJ.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
