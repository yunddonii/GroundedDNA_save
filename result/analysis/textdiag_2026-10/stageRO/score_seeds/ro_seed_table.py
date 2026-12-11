"""(RO seed expansion; copy of stageRO/score/ro_table.py 40c54ed4, diff ro_seed_table_vs_ro_table.diff: arm RO only, the seed is a
required argument (43 / 44) used in every record name, and the table records its seed. Everything else unchanged.)
RO / TSOT table for ONE base, dataset and endpoint (stageRO/DESIGN_RO_TSOT.md Endpoints + Amendment 1 items 3-5). Reads only the
records the runner wrote; recomputes no score. Both arms of the base (RO, TSOT) are read SEPARATELY against the same own base; arms and
bases are never pooled.
Inputs per arm: the paired sr_score.py JSON (--baseline = the own base), the t2_near.py record, the ro_primary.py record, the ro_check
verify records of arm and base (gate passed), and the ro_mech.py records of arm and base (descriptive only).
Items per arm (True = met, False = not met, "NA" = undefined / unsupported = NOT met, "n/a" = not applicable to this dataset):
  primary         ro_primary: met iff the paired 95 % upper bound of mean per-query count (arm - base) < 0
  own_precision   per own local axis (coco slot1/O, slot3/A, slot4/L; nus / flickr slot1/object, slot4/scene): own-slot SR pair
                  precision (validated integer counts, stageSR/tcsr/tcsr_table.pair_metrics) arm >= base - .01
  own_E1          per own local axis: own-slot coverage E1 = TP / S, arm >= .90 x base
  A_ap            per judged axis (coco O, A, L; nus / flickr object, scene): SR A-layer AP@R (query-macro) arm >= base - .01; support
                  (effective queries) and missingness (axis coverage, queries without a judged gallery item) shown
  legacy_map      legacy val mAP@R (extraction sidecar, verify gate passed for both) arm >= base - .008
  gf_tie_map      final-GF tie-aware mAP@R (R 5000; ro_primary) arm >= base - .008
  p_shared_d0     label-overlap proxy P(>= 1 shared label | d = 0) (ro_primary; unlabelled gallery items stay in its denominator; not
                  confirmed-negative precision) arm >= base - .01
  s10             COCO only: the paired s@10 interval (cs_score convention) is not entirely < 0
  dataset met     primary AND every applicable guard item True. Flickr: every SR axis is PROVISIONAL (sr_axes.PROVISIONAL); the table
                  gives BOTH readings, never choosing: (R1) the provisional SR guards are evaluated as computed; (R2) the provisional
                  SR guards are not evaluable -> NA -> Flickr cannot be met. COCO / NUS: R1 = R2. R2 is BINDING (supervision decision,
                  audit_RO_TSOT_score_package_20261203, before any arm metric); R1 is descriptive sensitivity only.
Descriptive (no item): near-sharing counts (t2_near, pass gate), P(d10 = 0), distinct gallery code rate, primary counts / shares / totals,
mechanism readouts (deployed student-anchor pairwise cosine, teacher anchor cosine, plan agreement pre / post mask with coverage).
Usage: ro_table.py --dataset DS --epoch EP --base NAME --score_dir D --near_dir D --primary_dir D --verify_dir D --mech_dir D --out OUT.md
       (writes OUT.md and OUT.json once)"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import argparse
import json
import math
import os
from fractions import Fraction

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SEED = None            # set from --seed (43 / 44) in main(); every record name carries it
ARM_TYPES = ("RO",)
OWN = {"coco": ("slot1/O", "slot3/A", "slot4/L"), "nus": ("slot1/object", "slot4/scene"), "flickr": ("slot1/object", "slot4/scene")}
A_AXES = {"coco": ("O", "A", "L"), "nus": ("object", "scene"), "flickr": ("object", "scene")}
A_REPORT_ONLY = {"coco": ("O-p", "A1", "L1"), "nus": ("ambiguous",), "flickr": ("ambiguous",)}
PROVISIONAL_SR = {"flickr"}
TOL = {"own_precision": 0.01, "own_E1_ratio": 0.90, "A_ap": 0.01, "legacy_map": 0.008}
SR_ITEMS = ("own_precision", "own_E1", "A_ap")
DISPLAY = {"p_shared_d0": "label-overlap proxy P(>=1 shared label \\| d=0)"}
SCOPE = ("Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap "
         "is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not "
         "confirmed-negative precision.")


class TableError(RuntimeError):
    pass


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def tcsr():
    p = os.path.join(TD, "stageSR", "tcsr")
    if p not in sys.path:
        sys.path.insert(0, p)
    import tcsr_table as TT
    return TT


def item_diff(a, b, tol):
    """arm >= base - tol; NA when either value is undefined."""
    if not _num(a) or not _num(b):
        return {"arm": a, "base": b, "diff": None, "threshold": None, "met": "NA"}
    return {"arm": a, "base": b, "diff": a - b, "threshold": b - tol, "met": bool(a >= b - tol)}


def item_ratio(a, b, r, counts=None):
    """arm >= r x base; NA when either value is undefined. With integer counts ((TP_arm, S_arm), (TP_base, S_base)) the comparison is
    exact (fractions), so a value exactly at the threshold is met (no floating-point boundary error)."""
    if not _num(a) or not _num(b):
        return {"arm": a, "base": b, "ratio_threshold": r, "threshold": None, "met": "NA"}
    if counts is not None:
        (ta, sa), (tb, sb) = counts
        met = Fraction(int(ta), int(sa)) >= Fraction(str(r)) * Fraction(int(tb), int(sb))
    else:
        met = a >= r * b
    return {"arm": a, "base": b, "ratio_threshold": r, "threshold": r * b, "met": bool(met)}


def all_met(items, ds, reading):
    """reading R1 = SR guards as computed; R2 = provisional SR guards (Flickr) not evaluable. Returns (met, failed item list)."""
    failed = []
    if items["primary"]["met"] is not True:
        failed.append("primary")
    for k in ("own_precision", "own_E1", "A_ap"):
        for ax, v in items[k].items():
            if reading == "R2" and ds in PROVISIONAL_SR:
                failed.append(f"{k}/{ax} (provisional, not evaluable under R2)")
            elif v["met"] is not True:
                failed.append(f"{k}/{ax}")
    for k in ("legacy_map", "gf_tie_map", "p_shared_d0"):
        if items[k]["met"] is not True:
            failed.append(k)
    s = items["s10"]
    if ds == "coco":
        if s.get("met") is not True:
            failed.append("s10")
    elif s.get("met") != "n/a":
        raise TableError("s10 must be n/a outside COCO")
    return (not failed), failed


def arm_items(ds, arm, base, score, near, prim, ver_arm, ver_base):
    """All guard / primary items of one arm vs its own base. Refuses records that do not belong together."""
    TT = tcsr()
    an, bn = f"{arm}_s{SEED}", f"{base}_s{SEED}"
    if set(score.get("models", {})) != {an, bn} or f"bootstrap_vs_{bn}" not in score:
        raise TableError(f"{ds} {arm}: sr_score JSON is not the paired {an} vs {bn} scoring")
    if (score.get("population_check") or {}).get("same_rows_same_order") is not True:
        raise TableError(f"{ds} {arm}: sr_score population check missing")
    if near.get("pass") is not True or near.get("t2") != an or near.get("base") != bn:
        raise TableError(f"{ds} {arm}: near record missing / failed / for other arms")
    if prim.get("pass") is not True or prim.get("arm") != an or prim.get("base") != bn or prim.get("dataset") != ds:
        raise TableError(f"{ds} {arm}: primary record missing / failed / for other arms")
    for n in (an, bn):
        sp = os.path.abspath(score["inputs"][n]["path"])
        if prim["inputs"].get(n, [None, None]) != [sp, score["inputs"][n]["sha256"]]:
            raise TableError(f"{ds} {arm}: primary and sr_score read different code files for {n}")
    prov = ds in PROVISIONAL_SR
    it = {"primary": {**prim["primary"]["bootstrap_arm_minus_base"], "met": prim["primary"]["met"], "rule": prim["primary"]["rule"],
                      "n_query_used": prim["primary"]["n_query_used"], "n_query_excluded": prim["primary"]["n_query_excluded"]}}
    it["own_precision"], it["own_E1"] = {}, {}
    for k in OWN[ds]:
        pa, pb = TT.pair_metrics(score["models"][an]["pairs"][k]), TT.pair_metrics(score["models"][bn]["pairs"][k])
        it["own_precision"][k] = {**item_diff(pa["precision"], pb["precision"], TOL["own_precision"]), "counts_arm": pa["counts"],
                                  "counts_base": pb["counts"], "provisional": prov}
        it["own_E1"][k] = {**item_ratio(pa["E1"], pb["E1"], TOL["own_E1_ratio"],
                                        ((pa["counts"]["TP"], pa["counts"]["S"]), (pb["counts"]["TP"], pb["counts"]["S"]))),
                           "counts_arm": pa["counts"], "counts_base": pb["counts"],
                           "provisional": prov}
    it["A_ap"] = {}
    for ax in A_AXES[ds]:
        A_a, A_b = score["models"][an]["A"][ax], score["models"][bn]["A"][ax]
        cov = score["models"][bn]["coverage"][ax]
        it["A_ap"][ax] = {**item_diff(A_a.get("ap"), A_b.get("ap"), TOL["A_ap"]), "support_arm": A_a.get("ap_n"),
                          "support_base": A_b.get("ap_n"), "axis_coverage_queries": cov.get("coverage"),
                          "queries_without_judged_gallery": cov.get("queries_without_judged_gallery"),
                          "judged_exclusion_rate_mean": cov.get("judged_exclusion_rate_mean"),
                          "interval": score[f"bootstrap_vs_{bn}"][an].get(f"A/{ax}/ap"), "provisional": prov}
        if it["A_ap"][ax]["met"] != "NA" and (A_a.get("ap_n") or 0) == 0:
            it["A_ap"][ax]["met"] = "NA"
    for nm, v in (("arm", ver_arm), ("base", ver_base)):
        if v.get("pass") is not True:
            raise TableError(f"{ds} {arm}: verify record of the {nm} did not pass")
    it["legacy_map"] = item_diff(ver_arm["values"]["legacy_in_extraction"], ver_base["values"]["legacy_in_extraction"], TOL["legacy_map"])
    g = prim["guards_from_codes"]
    it["gf_tie_map"] = dict(g["gf_tie_map"])
    it["p_shared_d0"] = {**g["p_shared_d0"], "label": "label-overlap proxy P(>= 1 shared label | d = 0); unlabelled gallery items stay in "
                                                       "the denominator; not confirmed-negative precision"}
    it["s10"] = dict(g["s10"])
    it["report_only"] = {"A_ap": {ax: {"arm": score["models"][an]["A"].get(ax, {}).get("ap"), "base": score["models"][bn]["A"].get(ax, {}).get("ap")}
                                  for ax in A_REPORT_ONLY[ds]},
                         "near": {k: {n: near["pairs"][k][n]["near"] for n in (an, bn)} for k in near.get("pairs", {})},
                         "primary_descriptive": prim["primary"]["descriptive"], "descriptive": prim["descriptive"]}
    for r in ("R1", "R2"):
        met, failed = all_met(it, ds, r)
        it[f"dataset_met_{r}"] = met
        it[f"failed_{r}"] = failed
    return it


def fmt(x, nd=4):
    if x is None or x == "NA":
        return "NA"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}" if _num(x) else str(x)


def mark(m):
    return {True: "met", False: "NOT met", "NA": "NA (not met)", "n/a": "n/a"}.get(m, str(m))


def render(ds, ep, base, T):
    L = [f"# RO table — {base} family, {ds}, e{ep:03d} (seed {SEED}; validation)", "",
         "Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. "
         + ("Flickr SR axes are PROVISIONAL: R2 (BINDING) treats them as not evaluable, so Flickr is not evaluable for the semantic "
            "verdict (not evidence of worsening); R1 evaluates them as descriptive sensitivity only." if ds in PROVISIONAL_SR else ""), ""]
    for at in ARM_TYPES:
        it = T["arms"][at]
        p = it["primary"]
        L += [f"## {base}{at} vs {base}", "",
              f"- primary ({p['rule']}): diff {fmt(p.get('diff'))} [{fmt(p.get('lo'))}, {fmt(p.get('hi'))}] n {p.get('n')} -> {mark(p['met'])}",
              "", "| guard | axis | arm | base | threshold | result |", "|---|---|---|---|---|---|"]
        for k in ("own_precision", "own_E1", "A_ap"):
            for ax, v in it[k].items():
                L.append(f"| {k} | {ax} | {fmt(v.get('arm'))} | {fmt(v.get('base'))} | {fmt(v.get('threshold'))} | {mark(v['met'])} |")
        for k in ("legacy_map", "gf_tie_map", "p_shared_d0"):
            v = it[k]
            L.append(f"| {DISPLAY.get(k, k)} | - | {fmt(v.get('arm'))} | {fmt(v.get('base'))} | {fmt(v.get('threshold'))} | {mark(v['met'])} |")
        s = it["s10"]
        L.append(f"| s10 interval | - | {fmt(s.get('arm'))} | {fmt(s.get('base'))} | not all < 0 | {mark(s['met'])} |")
        L += ["", f"- dataset met (R2, binding): {fmt(it['dataset_met_R2'])}; failed: {', '.join(it['failed_R2']) or '-'}",
              f"- dataset met (R1, descriptive sensitivity only): {fmt(it['dataset_met_R1'])}; failed: {', '.join(it['failed_R1']) or '-'}", ""]
    L += ["## Descriptive (no item)", "", "| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |",
          "|---|---|---|---|---|---|---|---|---|"]
    for nm, d in T["descriptive_rows"].items():
        m = d.get("mech") or {}
        L.append(f"| {nm} | {fmt(d.get('P_d10_eq_0'))} | {fmt(d.get('distinct_gallery_code_rate'))} | {fmt(m.get('pc_dep'))} | {fmt(m.get('pc_T'))} | "
                 f"{fmt(m.get('ct'))} | {fmt(m.get('agree_pre'))} | {fmt(m.get('agree_post'))} | {fmt(m.get('post_valid_row_coverage_pooled'))} |")
    L += ["", "agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses "
              "(TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.", "", SCOPE]
    return "\n".join(L) + "\n"


def build(ds, ep, base, score_dir, near_dir, primary_dir, verify_dir, mech_dir):
    E3 = f"e{ep:03d}"
    T = {"schema": "ro_table/1", "dataset": ds, "epoch": ep, "base": base, "seed": SEED, "arms": {}, "descriptive_rows": {}, "inputs": {}}
    ver_base = json.load(open(os.path.join(verify_dir, f"{base}_{ds}_s{SEED}_{E3}_verify.json")))
    mech = {}
    for nm in [base] + [base + at for at in ARM_TYPES]:
        p = os.path.join(mech_dir, f"{nm}_{ds}_s{SEED}.json")
        mj = json.load(open(p))
        if mj.get("gates_ok") is not True:
            raise TableError(f"{nm}: mechanism record gates failed")
        mech[nm] = mj["summary"]
    for at in ARM_TYPES:
        arm = base + at
        stem = f"{ds}_{arm}_vs_{base}_s{SEED}"
        files = {"score": os.path.join(score_dir, stem + ".json"), "near": os.path.join(near_dir, stem + "_near.json"),
                 "primary": os.path.join(primary_dir, stem + "_primary.json"),
                 "verify_arm": os.path.join(verify_dir, f"{arm}_{ds}_s{SEED}_{E3}_verify.json")}
        J = {k: json.load(open(p)) for k, p in files.items()}
        T["inputs"][at] = files
        T["arms"][at] = arm_items(ds, arm, base, J["score"], J["near"], J["primary"], J["verify_arm"], ver_base)
        d = J["primary"]["descriptive"]
        for nm in (f"{base}_s{SEED}", f"{arm}_s{SEED}"):
            T["descriptive_rows"].setdefault(nm.rsplit("_s", 1)[0], {**{k: d[nm][k] for k in ("P_d10_eq_0", "distinct_gallery_code_rate")},
                                                                     "mech": mech[nm.rsplit("_s", 1)[0]]})
    return T


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("dataset", "base", "score_dir", "near_dir", "primary_dir", "verify_dir", "mech_dir", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--epoch", required=True, type=int)
    ap.add_argument("--seed", required=True, type=int, choices=(43, 44))
    a = ap.parse_args(argv)
    global SEED
    SEED = a.seed
    jp = os.path.splitext(a.out)[0] + ".json"
    if os.path.exists(a.out) or os.path.exists(jp):
        print("[ro-table] output exists; refusing", file=sys.stderr)
        return 2
    try:
        T = build(a.dataset, a.epoch, a.base, a.score_dir, a.near_dir, a.primary_dir, a.verify_dir, a.mech_dir)
        md = render(a.dataset, a.epoch, a.base, T)
    except (TableError, KeyError, OSError, ValueError) as ex:
        print(f"[ro-table] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1
    with open(jp, "x") as f:
        json.dump(T, f, indent=1, allow_nan=False)
    with open(a.out, "x") as f:
        f.write(md)
    print(f"[ro-table] {a.base} s{a.seed} {a.dataset} e{a.epoch:03d} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
