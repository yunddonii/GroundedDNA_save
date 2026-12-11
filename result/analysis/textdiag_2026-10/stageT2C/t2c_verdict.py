"""T2C verdict (PREREGISTRATION_T2C.md section 5). Reads the six score json (score_<BASE>_<ds>.json) only; recomputes no score.
Per base (CURRENT, CPD) separately; judged datasets COCO and NUS; judged axes A_d = COCO {O, A, L} (O-p is a sensitivity of O and is
NOT judged), NUS {object, scene}; h = ceil(|A_d| / 2).
  M1  #axes with (W - R) near-E1 interval lo > 0  >= h       (an axis with a missing value does not count)
  M2  #axes with (W - K1) near-E1 interval lo > 0 >= h       (idem)
  G1  no axis with (W - K1) exact-precision interval hi < 0   (any missing value on a judged axis -> NOT ESTABLISHED)
  G2  legacy mAP@R(W) >= legacy mAP@R(K1) - .008              (missing -> NOT ESTABLISHED)
  G3  no axis with (W - K1) own-slot B-layer AP interval hi < 0 (missing -> NOT ESTABLISHED)
A base is "기제 확인(학습 arm 후보)" when COCO and NUS both pass M1, M2, G1, G2, G3; otherwise "기제 미확인". NOT ESTABLISHED is not a pass.
Rule E (E - K1) and Flickr are computed with the same items and reported only. No automatic adoption; a training arm is the user's
decision; scientific_goal_met=false.
Usage: t2c_verdict.py --scores DIR --out OUT.json   (writes OUT.json and OUT.md once)"""
import argparse
import json
import math
import os
import sys

BASES = ("CURRENT", "CPD")
JUDGED = ("coco", "nus")
DATASETS = ("coco", "nus", "flickr")
AXES = {"coco": ("O", "A", "L"), "nus": ("object", "scene"), "flickr": ("object", "scene")}
GUARD = 0.008
NE = "NOT ESTABLISHED"
LABEL_OK, LABEL_NO = "기제 확인(학습 arm 후보)", "기제 미확인"


def _lo(d):
    return None if d is None else d.get("lo")


def _hi(d):
    return None if d is None else d.get("hi")


def judge(score, rule="W"):
    """One dataset score json -> items. rule 'W' (primary) or 'E' (report only; E - K1 replaces W - K1, M1 uses W - R unchanged)."""
    ds = score["dataset"]
    axes = AXES[ds]
    h = math.ceil(len(axes) / 2)
    comp = score["comparisons"]
    xk = comp[f"{rule}-K1"]
    wr = comp["W-R"]
    it, per = {}, {}
    n1 = n2 = 0
    g1_bad = g1_na = g3_bad = g3_na = False
    for ax in axes:
        m1 = _lo(wr["pairs"][ax]["near"]["E1"])
        m2 = _lo(xk["pairs"][ax]["near"]["E1"])
        g1 = _hi(xk["pairs"][ax]["exact"]["precision"])
        g3 = _hi(xk["B_own"][ax])
        per[ax] = {"M1_lo": m1, "M2_lo": m2, "G1_hi": g1, "G3_hi": g3}
        n1 += int(m1 is not None and m1 > 0)
        n2 += int(m2 is not None and m2 > 0)
        if g1 is None:
            g1_na = True
        elif g1 < 0:
            g1_bad = True
        if g3 is None:
            g3_na = True
        elif g3 < 0:
            g3_bad = True
    it["M1"] = n1 >= h
    it["M2"] = n2 >= h
    it["G1"] = NE if g1_na else (not g1_bad)
    it["G3"] = NE if g3_na else (not g3_bad)
    rules = score["rules_by_name"]
    lx = (rules.get(rule) or {}).get("label", {}).get("legacy_mAP_at_R")
    lk = (rules.get("K1") or {}).get("label", {}).get("legacy_mAP_at_R")
    it["G2"] = NE if (lx is None or lk is None) else (lx >= lk - GUARD)
    passed = all(it[k] is True for k in ("M1", "M2", "G1", "G2", "G3"))
    return {"dataset": ds, "rule": rule, "h": h, "n_axes_M1": n1, "n_axes_M2": n2, "items": it, "pass": passed,
            "legacy": {"rule": lx, "K1": lk}, "per_axis": per}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[t2c-verdict] {a.out} exists; refusing", file=sys.stderr)
        return 2
    res = {"bases": {}, "report_only": {}}
    for b in BASES:
        sc = {}
        for ds in DATASETS:
            j = json.load(open(os.path.join(a.scores, f"score_{b}_{ds}.json")))
            if j.get("pass") is not True or j.get("base") != b or j.get("dataset") != ds:
                raise SystemExit(f"[t2c-verdict] score_{b}_{ds}.json is not a passing record of this base / dataset")
            sc[ds] = j
        judged = {ds: judge(sc[ds]) for ds in JUDGED}
        ok = all(judged[ds]["pass"] for ds in JUDGED)
        res["bases"][b] = {"judged": judged, "pass": ok, "label": LABEL_OK if ok else LABEL_NO}
        res["report_only"][b] = {"flickr_W": judge(sc["flickr"]), **{f"{ds}_E": judge(sc[ds], "E") for ds in DATASETS}}
    res["note"] = ("what-if on top-1-trained checkpoints; 3/3-style counts are interval-based and uncorrected; CURRENT and CPD are never "
                   "pooled; no automatic adoption; a training arm is the user's decision; scientific_goal_met=false")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    L = ["# T2C verdict (pre-registered, PREREGISTRATION_T2C.md section 5)", ""]
    for b in BASES:
        r = res["bases"][b]
        L.append(f"- {b}: {r['label']}")
    L += ["", "| base | dataset | M1 | M2 | G1 | G2 | G3 | pass |", "|---|---|---|---|---|---|---|---|"]
    for b in BASES:
        for ds in JUDGED:
            j = res["bases"][b]["judged"][ds]
            L.append(f"| {b} | {ds} | " + " | ".join(str(j["items"][k]) for k in ("M1", "M2", "G1", "G2", "G3")) + f" | {j['pass']} |")
        f = res["report_only"][b]["flickr_W"]
        L.append(f"| {b} | flickr (report only) | " + " | ".join(str(f["items"][k]) for k in ("M1", "M2", "G1", "G2", "G3")) + f" | {f['pass']} |")
    L += ["", "Rule E and per-axis values: see the JSON. Descriptive; not an adoption decision."]
    with open(os.path.splitext(a.out)[0] + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:4]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
