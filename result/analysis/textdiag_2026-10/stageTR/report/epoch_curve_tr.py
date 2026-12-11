"""(2026-12-09, descriptive, standing order 2026-10-14) Epoch sensitivity of BU0TPR vs BU0 from log.csv rows at every 5th epoch
(e004, e009, ..., e059 = the checkpoint epochs), paired by seed. No verdict; the pre-registered verdict is TABLE_TR (P and L only).
Derived from stageTK/report/epoch_curve_tk.py. Usage: epoch_curve_tr.py OUT_PREFIX   (writes OUT_PREFIX.json / .md, refuses to overwrite)"""
import csv, importlib.util, json, math, os, sys
spec = importlib.util.spec_from_file_location("ck", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTR/check_tr.py")
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
G = C.G
K = ["eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean", "train_routing_mean_effective_k", "val_routing_mean_effective_k"]
EPOCHS = list(range(4, 60, 5))
out = sys.argv[1]
for x in (out + ".json", out + ".md"):
    assert not os.path.exists(x), f"{x} exists"


def rows(run, extra=()):
    d = {}
    with open(os.path.join(run, "log.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            e = int(r["epoch"])
            if e in EPOCHS:
                v = {}
                for k in K + list(extra):
                    try:
                        v[k] = float(r[k])
                    except (KeyError, ValueError):
                        v[k] = float("nan")
                d[e] = v
    return d


res = {}
for ds in G.STEM:
    per = {}
    for s in G.SEEDS:
        m, w = C.run_dirs(ds, G.arm_tag(ds, s))
        assert len(m) == 1 and not w, (ds, s, m, w)
        a, b = rows(m[0], ("val_routing_fraction_all_slots",)), rows(C.bu0_dir(ds, s))
        assert set(a) == set(b) == set(EPOCHS), (ds, s, sorted(a), sorted(b))
        per[s] = {e: {k: a[e][k] - b[e][k] for k in K} | {"arm_val_k": a[e]["val_routing_mean_effective_k"],
                                                         "bu0_val_k": b[e]["val_routing_mean_effective_k"],
                                                         "arm_val_all4": a[e]["val_routing_fraction_all_slots"]} for e in EPOCHS}
    res[ds] = {e: {k: sum(per[s][e][k] for s in G.SEEDS) / 3 for k in K + ["arm_val_k", "bu0_val_k", "arm_val_all4"]}
               | {"dmAP_by_seed": [per[s][e]["eval_mAP_at_R"] for s in G.SEEDS]} for e in EPOCHS}
with open(out + ".json", "x") as fh:
    json.dump({"arm": G.ARM, "delta": "BU0TPR - BU0, mean of 3 seeds (nan if a value is missing); arm_val_all4 = arm val_routing_fraction_all_slots (BU0 has no such column)",
               "curves": {ds: {str(e): v for e, v in c.items()} for ds, c in res.items()}}, fh, indent=1)
f = lambda x: "NA" if not math.isfinite(x) else f"{x:+.4f}"
g = lambda x: "NA" if not math.isfinite(x) else f"{x:.3f}"
md = [f"# {G.ARM} - BU0 at every 5th epoch (validation in-run eval, mean of seeds 42/43/44; descriptive, no verdict)", "",
      "| dataset | epoch | d mAP@R (s42/43/44) | mean d mAP@R | mean d unique | mean d dead | val effective k BU0 -> arm | mean d train effective k | arm val all-4 fraction |",
      "|---|---|---|---|---|---|---|---|---|"]
for ds, c in res.items():
    for e, v in c.items():
        md.append(f"| {ds} | e{e:03d} | " + "/".join(f(x) for x in v["dmAP_by_seed"]) +
                  f" | {f(v['eval_mAP_at_R'])} | {f(v['eval_unique_code_ratio'])} | {f(v['eval_dead_code_ratio_mean'])} | "
                  f"{g(v['bu0_val_k'])} -> {g(v['arm_val_k'])} | {f(v['train_routing_mean_effective_k'])} | {g(v['arm_val_all4'])} |")
with open(out + ".md", "x") as fh:
    fh.write("\n".join(md) + "\n")
print("\n".join(md))
