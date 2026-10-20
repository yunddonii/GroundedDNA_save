"""S2 deeper analysis (read-only over existing artefacts; means over seeds 42-44; descriptive, no test).
1. retrieval curve: validation mAP@R at the mid-evaluation epochs (log.csv) for S1b / S2c / S2n;
2. loss terms at the last epoch (train): the three text terms and the instance term;
3. per-axis A3 (primary reading, v3 reference, deployed codes): own-slot lift, other-slot lift and R, codeword and codon level.
Usage: analysis_s2.py  (prints markdown tables)"""
import csv, json, os, re
import numpy as np

B1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/eval_runs.txt"
B2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
A3 = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageS2/a3v2_s2"
LENS = {"coco": (39, 44), "nus": (4, 9), "flickr25k": (4, 9)}
ARMS = ("S1b", "S2c", "S2n")
AXES = ("C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type")
runs = {}
for f in (B1, B2):
    for line in open(f):
        p = line.split()
        if len(p) == 4 and re.match(r"^(S1b|S2c|S2n)_N\d+$", p[1]):
            runs[(p[0], p[1], int(p[2]))] = p[3]


def logrows(d):
    return list(csv.DictReader(open(os.path.join(d, "log.csv"))))


print("## 1. validation mAP@R by epoch (mean of 3 seeds)\n")
for ds in LENS:
    N = LENS[ds][1]
    curves = {}
    for arm in ARMS:
        per = []
        for s in (42, 43, 44):
            rows = logrows(runs[(ds, f"{arm}_N{N}", s)])
            per.append({int(r["epoch"]): float(r["eval_mAP_at_R"]) for r in rows if r.get("eval_mAP_at_R") not in (None, "", "nan")})
        eps = sorted(set.intersection(*[set(x) for x in per]))
        curves[arm] = {e: np.mean([x[e] for x in per]) for e in eps}
    eps = sorted(curves["S1b"])
    print(f"| {ds} N{N} epoch | " + " | ".join(str(e) for e in eps) + " |")
    print("|---|" + "---|" * len(eps))
    for arm in ARMS:
        print(f"| {arm} | " + " | ".join(f"{curves[arm][e]:.4f}" for e in eps) + " |")
    print()

print("## 2. loss terms at the last epoch (train, mean of 3 seeds; raw values, before lambda)\n")
TERMS = ("train_loss_text_hash_ntxent_add", "train_loss_xmodal_commit", "train_loss_text_code_kl", "train_loss_cibhash_ntxent")
print("| dataset, length | arm | " + " | ".join(t.replace("train_loss_", "") for t in TERMS) + " |")
print("|---|---|" + "---|" * len(TERMS))
for ds in LENS:
    for N in LENS[ds]:
        for arm in ARMS:
            v = [[float(logrows(runs[(ds, f"{arm}_N{N}", s)])[-1][t]) for s in (42, 43, 44)] for t in TERMS]
            print(f"| {ds} N{N} | {arm} | " + " | ".join(f"{np.mean(x):.4f}" for x in v) + " |")
print()

print("## 3. per-axis A3 (deployed; v3 reference): own lift / other lift / R, mean of 3 seeds\n")
for lvl in ("codeword", "codon"):
    print(f"### {lvl}\n")
    print("| dataset, length | arm | " + " | ".join(a.replace("C_", "") for a in AXES) + " |")
    print("|---|---|" + "---|" * len(AXES))
    for ds in LENS:
        for N in LENS[ds]:
            for arm in ARMS:
                cells = []
                for ax in AXES:
                    vals = []
                    for s in (42, 43, 44):
                        n = os.path.basename(runs[(ds, f"{arm}_N{N}", s)]).split("+", 1)[1].split("+bs")[0]
                        pa = json.load(open(os.path.join(A3, n + ".json")))[lvl]["lexical"]["per_axis"].get(ax)
                        if pa:
                            vals.append((pa["lift_own"], pa["lift_other_mean"], pa["R"]))
                    cells.append("—" if len(vals) < 3 else "{:.2f} / {:.2f} / {:+.3f}".format(*np.mean(vals, axis=0)))
                print(f"| {ds} N{N} | {arm} | " + " | ".join(cells) + " |")
    print()
