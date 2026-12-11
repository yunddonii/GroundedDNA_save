"""Bridge precheck of tf_pairs.py (PREREGISTRATION_TF.md section 2.2 / 6). Run INSIDE stageSR/v22_check/run_sandboxed.sh. CPU, stored
stage-TW codes only; outputs only under the scratch directory argv[1].
B1 COCO / NUS (P and L, seeds 42-44, arms BU0 and BU0TW, own axes + COCO O-p): recount counts == TW_SR_RESULTS abs_rows supports
   (tp, hu, sh, un, j; hj = tp + hu) exactly, and E1 / U1 / precision within 1e-12 of the stored exact values; the recount also equals the
   stored stage-TW (v2.1) scorer pair blocks (gate_vs_score) -> COCO / NUS axes unchanged under v2.2.
B2 Flickr (P and L, seeds, both arms, object / condition / scene): recount == the 12-10 Q2 own-pair recount (E1 / U1 / precision within
   1e-12, supports E1_support = sh, U1_support = un, precision_support = hj exactly) and == the Q2 v2.2-grouping scorer pair blocks.
B3 whole CLI path on the one real v2.2 entry output (stageSR/v22_check/out_entry_20261211, Flickr e009 s42): rc 0, pass, pairs == Q2.
B4 negative: same call with the two code paths swapped -> rc 1, pass false, no pair block."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRD = os.path.dirname(HERE)
sys.path.insert(0, SRD)
import tf_pairs as P  # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=False)
TWR = json.load(open(os.path.join(TD, "stageTW/sr/TW_SR_RESULTS_20261210.json")))
Q2 = json.load(open(os.path.join(TD, "stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json")))
EP = {"coco": (44, 59), "nus": (9, 59), "flickr": (9, 59)}
SEEDS = (42, 43, 44)
ARMS = ("BU0", "BU0TW")
TOL = 1e-12


def close(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= TOL)


def code(ds, ep, arm, s):
    return os.path.join(TD, "stageTW/sr/out/codes", ds, f"e{ep:03d}", f"{arm}_{ds}_s{s}.npz")


res, bad = {}, []
for ds in ("coco", "nus"):
    axes = P.setup(ds)
    n = 0
    for ep in EP[ds]:
        for s in SEEDS:
            codes = {f"{a}_s{s}": code(ds, ep, a, s) for a in ARMS}
            pr = P.recount(ds, codes, axes)
            sc = json.load(open(os.path.join(TD, "stageTW/sr/out/score/F3", ds, f"e{ep:03d}", f"{ds}_BU0TW_vs_BU0_s{s}.json")))
            g = P.gate_vs_score(pr, sc["models"])
            bad += [f"{ds} e{ep} s{s} gate {k}" for k, v in g.items() if not v]
            for a in ARMS:
                for axis, r in pr[f"{a}_s{s}"].items():
                    row = [x for x in TWR["abs_rows"] if x["arm"] == a and x["ds"] == ds and x["ep"] == ep and x["axis"] == axis]
                    if len(row) != 1:
                        bad.append(f"{ds} {a} e{ep} {axis}: {len(row)} TW rows"); continue
                    i = SEEDS.index(s)
                    sup = row[0]["supports"][i]
                    c = r["counts"]
                    ok = (all(sup[k] == c[k] for k in ("tp", "hu", "sh", "un", "j")) and c["hj"] == c["tp"] + c["hu"]
                          and close(r["E1"], row[0]["exact_E1"][i]) and close(r["U1"], row[0]["exact_U1"][i])
                          and close(r["precision"], row[0]["exact_precision"][i]))
                    n += 1
                    if not ok:
                        bad.append(f"{ds} {a} e{ep} s{s} {axis}: recount != TW exact")
    res[f"B1 {ds}: {n} (arm, endpoint, seed, axis) recounts = TW exact and v2.1 scorer blocks"] = not [b for b in bad if b.startswith(ds)]
axes = P.setup("flickr")
n, fb = 0, []
for ep in EP["flickr"]:
    for s in SEEDS:
        codes = {f"{a}_s{s}": code("flickr", ep, a, s) for a in ARMS}
        pr = P.recount("flickr", codes, axes)
        R = Q2["results"][f"e{ep:03d}_s{s}"]
        g = P.gate_vs_score(pr, R["models"])
        fb += [f"flickr e{ep} s{s} gate {k}" for k, v in g.items() if not v]
        for a in ARMS:
            for axis, r in pr[f"{a}_s{s}"].items():
                q = R["own_pairs_recount"][f"{a}_s{s}"][axis]
                c = r["counts"]
                n += 1
                if not (close(r["E1"], q["E1"]) and close(r["U1"], q["U1"]) and close(r["precision"], q["precision"])
                        and c["sh"] == q["E1_support"] and c["un"] == q["U1_support"] and c["hj"] == q["precision_support"]):
                    fb.append(f"flickr {a} e{ep} s{s} {axis}: recount != Q2")
bad += fb
res[f"B2 flickr: {n} recounts = Q2 recount and Q2 v2.2 scorer blocks"] = not fb
O = os.path.join(TD, "stageSR/v22_check/out_entry_20261211/v22_flickr_e009_s42.json")
side = json.load(open(O + ".contract.json"))
inp = {k: v["path"] for k, v in side["inputs"].items()}
cmd = [sys.executable, "-I", "-B", os.path.join(SRD, "tf_pairs.py"), "--dataset", "flickr", "--score", O]
o1 = os.path.join(SCR, "b3.json")
r1 = subprocess.run(cmd + sum((["--codes", f"{k}={v}"] for k, v in inp.items()), []) + ["--out", o1], capture_output=True, text=True, timeout=1800)
j1 = json.load(open(o1)) if os.path.exists(o1) else {}
R = Q2["results"]["e009_s42"]["own_pairs_recount"]
eq = j1.get("pass") is True and all(close(j1["pairs"][m][ax][k], R[m][ax][k]) for m in R for ax in R[m] for k in ("E1", "U1", "precision"))
res["B3 CLI on the real v2.2 entry output: rc 0, pass, = Q2"] = r1.returncode == 0 and eq
o2 = os.path.join(SCR, "b4.json")
sw = {"BU0TW_s42": inp["BU0_s42"], "BU0_s42": inp["BU0TW_s42"]}
r2 = subprocess.run(cmd + sum((["--codes", f"{k}={v}"] for k, v in sw.items()), []) + ["--out", o2], capture_output=True, text=True, timeout=1800)
j2 = json.load(open(o2)) if os.path.exists(o2) else {}
res["B4 swapped codes: rc 1, pass false, no pair block"] = r2.returncode == 1 and j2.get("pass") is False and "pairs" not in j2
for k, v in res.items():
    print(("OK   " if v else "FAIL ") + k)
for b in bad[:20]:
    print("  ", b)
print("B3 stderr tail:", r1.stderr[-300:].replace("\n", " | "))
print("ALL OK" if all(res.values()) else "NOT OK")
sys.exit(0 if all(res.values()) else 1)
