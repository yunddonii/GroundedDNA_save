"""TCX verdict (PREREGISTRATION_TCX.md §5 + AMEND1 A2-A4 + package v2 §7). Reads the tcx_table JSONs and the D-a collision JSONs only;
recomputes no score. Writes OUT.json and OUT.md once.

Per judged dataset d (coco, nus; flickr is reported with the same rows, never judged) and endpoint X (P = coco e044 / nus e009, and
L = e059, judged SEPARATELY; early endpoints are not judged), with the judged own-slot axes A_d (coco slot1/O, slot3/A, slot4/L;
nus slot1/object, slot4/scene) and h = ceil(|A_d| / 2):
  per axis and seed, from validated integer counts: E1, U1, precision (TC - BASE); own-slot AP mark from the scorer interval.
  up3(m) = all three seeds defined and > 0; down3(m) = all three defined and < 0; an axis with an undefined seed value is NA for m.
  (나) primary:  B1 #axes with up3(E1) >= h            (an NA axis does not count)
                 B2 no axis with down3(E1)             (NA on a judged axis -> NOT ESTABLISHED)
  (가) secondary: A1 #axes with up3(precision) >= h    (an NA axis does not count)
  both:          C1 no axis with up3(U1)              (NA -> NOT ESTABLISHED)
                 C2 no axis with own-slot AP ▼ in all three seeds (an NA mark on a judged axis -> NOT ESTABLISHED)
                 C3 mean BIOG mAP@R(TC) >= mean(BASE) - .008 over the three seeds (every value present and its verify gate passed,
                    else NOT ESTABLISHED)
                 C4 sum_seeds unrelated_colliding_pairs(TC) / sum(BASE) <= 1.00 at the BIOG stage, counts read raw; any run with
                    unrelated_pairs = 0 -> NOT ESTABLISHED; BASE sum 0 and TC sum 0 -> pass (new prospective rule, v2 §7); BASE 0, TC > 0 -> fail
  NOT ESTABLISHED counts as not passed. A verdict passes for X when COCO and NUS both pass.
  Labels: (나) pass -> "공유 개선 조건 충족(사전 등록 screen 기준)"; (가) pass and (나) not -> "선택성 조건 충족, 공유 개선 조건 미충족";
  neither -> "조건 미충족". No automatic adoption; P / L combinations read by the pre-registered table (§5.4).
Usage: tcx_verdict.py --tables DIR --da DIR --out OUT.json"""
import argparse
import json
import math
import os
import sys

JUDGED = ("coco", "nus")
DATASETS = ("coco", "nus", "flickr")
OWN = {"coco": ("slot1/O", "slot3/A", "slot4/L"), "nus": ("slot1/object", "slot4/scene"), "flickr": ("slot1/object", "slot4/scene")}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
SEEDS = (42, 43, 44)
GUARD_MAP = 0.008
COLL_MAX = 1.00
NE = "NOT ESTABLISHED"


def table(tdir, ds, ep):
    return json.load(open(os.path.join(tdir, f"TCX_TABLE_{ds}_e{ep:03d}.json")))


def diffs(rows, k, m):
    return [r[m]["diff"] for r in rows["P"][k]]


def up3(v):
    return None not in v and all(x > 0 for x in v)


def down3(v):
    return None not in v and all(x < 0 for x in v)


def collision(ddir, ds, ep, arm, s):
    j = json.load(open(os.path.join(ddir, f"collision_{ds}_e{ep:03d}_{arm}_s{s}.json")))
    b = j["BIOG"]
    return int(b["unrelated_colliding_pairs"]), int(b["unrelated_pairs"])


def judge(tdir, ddir, ds, ep):
    t = table(tdir, ds, ep)
    rows, ver = t["rows"], t["verify"]
    axes = OWN[ds]
    h = math.ceil(len(axes) / 2)
    per_axis = {}
    for k in axes:
        e1, u1, pr = diffs(rows, k, "E1"), diffs(rows, k, "U1"), diffs(rows, k, "precision")
        marks = [r["mark"] for r in rows["B"][k]]
        per_axis[k] = {"E1": e1, "U1": u1, "precision": pr, "ap_marks": marks,
                       "supports": [r["counts"] for r in rows["P"][k]]}
    it = {}
    n_e1 = sum(up3(per_axis[k]["E1"]) for k in axes)
    n_pr = sum(up3(per_axis[k]["precision"]) for k in axes)
    it["B1"] = n_e1 >= h
    it["A1"] = n_pr >= h
    it["B2"] = NE if any(None in per_axis[k]["E1"] for k in axes) else not any(down3(per_axis[k]["E1"]) for k in axes)
    it["C1"] = NE if any(None in per_axis[k]["U1"] for k in axes) else not any(up3(per_axis[k]["U1"]) for k in axes)
    it["C2"] = NE if any("NA" in per_axis[k]["ap_marks"] for k in axes) else not any(all(m == "▼" for m in per_axis[k]["ap_marks"]) for k in axes)
    maps = {}
    ok_map = True
    for arm in ("TC", "BASE"):
        vals = []
        for s in SEEDS:
            v = ver.get(f"{arm}_{ds}_s{s}_e{ep:03d}")
            x = None if not v or v.get("pass") is not True else (v.get("values") or {}).get("legacy_in_extraction")
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
                ok_map = False
            vals.append(x)
        maps[arm] = vals
    if ok_map:
        mt, mb = sum(maps["TC"]) / 3, sum(maps["BASE"]) / 3
        it["C3"] = mt >= mb - GUARD_MAP
    else:
        mt = mb = None
        it["C3"] = NE
    cc = {arm: [collision(ddir, ds, ep, arm, s) for s in SEEDS] for arm in ("TC", "BASE")}
    if any(n == 0 for arm in cc for _, n in cc[arm]):
        it["C4"], ratio = NE, None
    else:
        st, sb = sum(c for c, _ in cc["TC"]), sum(c for c, _ in cc["BASE"])
        if sb == 0:
            it["C4"], ratio = (st == 0), None
        else:
            ratio = st / sb
            it["C4"] = ratio <= COLL_MAX
    na_ok = all(it[k] is True for k in ("B1", "B2", "C1", "C2", "C3", "C4"))
    ga_ok = all(it[k] is True for k in ("A1", "C1", "C2", "C3", "C4"))
    return {"dataset": ds, "epoch": ep, "h": h, "n_axes_E1_up3": n_e1, "n_axes_precision_up3": n_pr, "items": it,
            "na_pass": na_ok, "ga_pass": ga_ok, "mAP": {"TC": maps["TC"], "BASE": maps["BASE"], "mean_TC": mt, "mean_BASE": mb},
            "collision": {"TC": cc["TC"], "BASE": cc["BASE"], "ratio_of_sums": ratio}, "per_axis": per_axis}


def label(na, ga):
    if na:
        return "공유 개선 조건 충족(사전 등록 screen 기준)"
    if ga:
        return "선택성 조건 충족, 공유 개선 조건 미충족"
    return "조건 미충족"


def combo(p, l):
    return {(True, True): "두 길이 모두 성립", (True, False): "recipe 길이에서 성립, 긴 학습에서 유지되지 않음 (후보 지위는 P 판정)",
            (False, True): "긴 길이에서만 나타난 후보 (P 실패를 대체하지 않음; 길이 변경은 별도 확인 대상)",
            (False, False): "두 길이 모두 지지되지 않음"}[(p, l)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tables", "--da", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcx-verdict] {a.out} exists; refusing", file=sys.stderr)
        return 2
    res = {"judged": {}, "reported_flickr": {}}
    for which, epf in (("P", lambda d: PRIMARY[d]), ("L", lambda d: 59)):
        res["judged"][which] = {d: judge(a.tables, a.da, d, epf(d)) for d in JUDGED}
        res["reported_flickr"][which] = judge(a.tables, a.da, "flickr", epf("flickr"))
        na = all(res["judged"][which][d]["na_pass"] for d in JUDGED)
        ga = all(res["judged"][which][d]["ga_pass"] for d in JUDGED)
        res["judged"][which]["_verdict"] = {"na_pass": na, "ga_pass": ga, "label": label(na, ga)}
    vp, vl = res["judged"]["P"]["_verdict"], res["judged"]["L"]["_verdict"]
    res["combination"] = {"na": combo(vp["na_pass"], vl["na_pass"]), "ga": combo(vp["ga_pass"], vl["ga_pass"])}
    res["note"] = "screen verdict; 3/3 signs are descriptive, intervals uncorrected; no automatic adoption; scientific_goal_met=false"
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    L = ["# TCX verdict (pre-registered screen)", "", f"- P: {vp['label']}  (나 {vp['na_pass']}, 가 {vp['ga_pass']})",
         f"- L (e059): {vl['label']}  (나 {vl['na_pass']}, 가 {vl['ga_pass']})", f"- P / L 조합 (나): {res['combination']['na']}",
         f"- P / L 조합 (가): {res['combination']['ga']}", "", "| endpoint | dataset | B1 | B2 | A1 | C1 | C2 | C3 | C4 | 나 | 가 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for which in ("P", "L"):
        for d in JUDGED + ("flickr",):
            r = res["judged"][which][d] if d in JUDGED else res["reported_flickr"][which]
            i = r["items"]
            L.append(f"| {which} e{r['epoch']:03d} | {d}{' (report only)' if d == 'flickr' else ''} | " +
                     " | ".join(str(i[k]) for k in ("B1", "B2", "A1", "C1", "C2", "C3", "C4")) + f" | {r['na_pass']} | {r['ga_pass']} |")
    L += ["", "Per-axis per-seed values and supports: see the JSON (per_axis). Descriptive; not an adoption decision."]
    with open(os.path.splitext(a.out)[0] + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:6]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
