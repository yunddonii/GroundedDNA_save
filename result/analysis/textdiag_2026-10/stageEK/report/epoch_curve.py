"""(2026-12-08, descriptive, standing order 2026-10-14) Epoch sensitivity of an EK arm vs BU0 from log.csv eval rows (every epoch
that carries eval_mAP_at_R), paired by seed. No verdict; the pre-registered verdict is TABLE_EK (P and L only).
  epoch_curve.py ARM OUT_PREFIX"""
import csv, json, math, os, sys
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageEK")
import importlib.util
spec = importlib.util.spec_from_file_location("ck", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageEK/check_ek.py")
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = C.G
K = ["eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean"]
arm, out = sys.argv[1], sys.argv[2]


def rows(run):
    d = {}
    for r in csv.DictReader(open(os.path.join(run, "log.csv"), newline="")):
        try:
            v = {k: float(r[k]) for k in K}
        except (KeyError, ValueError):
            continue
        if all(math.isfinite(x) for x in v.values()):
            d[int(r["epoch"])] = v
    return d


res = {}
for ds in G.STEM:
    per = {}
    for s in G.SEEDS:
        m, w = C.run_dirs(ds, G.arm_tag(arm, ds, s))
        assert len(m) == 1 and not w, (ds, s, m, w)
        a, b = rows(m[0]), rows(C.bu0_dir(ds, s))
        per[s] = {e: {k: a[e][k] - b[e][k] for k in K} for e in sorted(set(a) & set(b))}
    eps = sorted(set.intersection(*[set(v) for v in per.values()]))
    res[ds] = {e: {k: sum(per[s][e][k] for s in G.SEEDS) / 3 for k in K} | {"dmAP_by_seed": [per[s][e]["eval_mAP_at_R"] for s in G.SEEDS]} for e in eps}
json.dump({"arm": arm, "delta": "arm - BU0, mean of 3 seeds", "curves": {ds: {str(e): v for e, v in c.items()} for ds, c in res.items()}},
          open(out + ".json", "x"), indent=1)
md = [f"# {arm} - BU0 by epoch (validation in-run eval, mean of seeds 42/43/44; descriptive, no verdict)", "",
      "| dataset | epoch | d mAP@R (s42/43/44) | mean d mAP@R | mean d unique | mean d dead |", "|---|---|---|---|---|---|"]
for ds, c in res.items():
    for e, v in c.items():
        md.append(f"| {ds} | e{e:03d} | " + "/".join(f"{x:+.4f}" for x in v["dmAP_by_seed"]) +
                  f" | {v['eval_mAP_at_R']:+.4f} | {v['eval_unique_code_ratio']:+.4f} | {v['eval_dead_code_ratio_mean']:+.4f} |")
open(out + ".md", "x").write("\n".join(md) + "\n")
print("\n".join(md))
