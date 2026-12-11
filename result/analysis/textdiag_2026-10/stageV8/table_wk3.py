"""(2026-11-25, stage V8 round 10; docs/research_supervision_20261031/plan_W_diagnosis_20261125.md v2 section 3, supervision audit
audit_SR_W_BB_plans_20261125 B5) WK3 = CPD + lambda_wasserstein .45 (x3), seed 42. CPD-referenced seed-extension candidate table.

Separate from compare_step.py (which stays the CURRENT-referenced screen). No model forward. Reads out/CPD/compare.json and
out/WK3/compare.json (both must be COMPLETE and hold the same CURRENT seed-42 readings), and the two runs' log.csv for the
reported-only mechanism (final-epoch training Wasserstein value).

Seed-extension candidate rule (fixed before the cells; NOT a contribution test): on >= 2 of 3 datasets all of
  precision up on >= 3 of 4 axes (strict >), E1 not down on >= 3 of 4 axes (>=), mean decoding AP >= CPD - .01,
  no-label collision (BIOG) <= CPD, mAP@R >= CPD - .008.
A missing value (None / non-finite) makes its item 'NA' = not met. W value, plan sharpness and teacher / student agreement are
reported only and never counted.

Writes out/R10/TABLE_WK3.md + .json once.   table_wk3.py"""
import importlib.machinery, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
G = ("coco_T10W15", "nus_base", "flickr25k_base")
AXN = ("primary", "slot 2", "action", "scene")
REF, ARM = "CPD", "WK3"
MAP_TOL, DEC_TOL = 0.008, 0.01


def _load(name):
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, ld)); ld.exec_module(m); return m


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def cell(R, i):
    n = R["near"][str(i)]
    return {"E1": fnum(n["E1"]), "prec": fnum(n["bd"]["0"]["p_share_given_d"]), "U1": fnum(n["U1"]),
            "dec": fnum(R["dec"]["AP"][i]), "cov": fnum(R["dec"]["cov"][i])}


def dataset_row(R):
    return {"mAP": fnum(R["mAP"]), "U_over_N": fnum(R["coll"]["U_over_N"]), "pair": fnum(R["coll"]["pair_collision"]),
            "nolabel": fnum(R["coll"]["unrelated_pair_collision"]), "S4": fnum(R["S4"])}


def _gt(a, b):
    return None if a is None or b is None else a > b


def _ge(a, b):
    return None if a is None or b is None else a >= b


def candidacy_one(cells, d):
    """cells: 4 dicts {REF: cell, ARM: cell}; d: {REF: dataset_row, ARM: dataset_row}. Returns the per-dataset items."""
    up = [_gt(c[ARM]["prec"], c[REF]["prec"]) for c in cells]
    nd = [_ge(c[ARM]["E1"], c[REF]["E1"]) for c in cells]
    decs = {k: [c[k]["dec"] for c in cells] for k in (REF, ARM)}
    md = {k: (None if any(v is None for v in decs[k]) else sum(decs[k]) / 4.0) for k in (REF, ARM)}
    r = {"prec_up": sum(bool(x) for x in up), "prec_na": sum(x is None for x in up),
         "E1_not_down": sum(bool(x) for x in nd), "E1_na": sum(x is None for x in nd),
         "mean_dec": [md[REF], md[ARM]],
         "dec_ok": None if md[REF] is None or md[ARM] is None else md[ARM] >= md[REF] - DEC_TOL,
         "nolabel_ok": None if d[REF]["nolabel"] is None or d[ARM]["nolabel"] is None else d[ARM]["nolabel"] <= d[REF]["nolabel"],
         "mAP_delta": None if d[REF]["mAP"] is None or d[ARM]["mAP"] is None else d[ARM]["mAP"] - d[REF]["mAP"]}
    r["mAP_ok"] = None if r["mAP_delta"] is None else d[ARM]["mAP"] >= d[REF]["mAP"] - MAP_TOL
    r["items_met"] = bool(r["prec_up"] >= 3 and r["E1_not_down"] >= 3 and r["dec_ok"] is True
                          and r["nolabel_ok"] is True and r["mAP_ok"] is True)
    return r


def candidacy(per_dataset):
    """per_dataset: {g: candidacy_one result}. Candidate = items met on >= 2 of 3 datasets."""
    n = sum(1 for g in G if per_dataset[g]["items_met"])
    return {"datasets_met": n, "seed_extension_candidate": n >= 2}


def final_w(B, g, arm):
    rows = B.rows(B.rdir(B.tag(g, arm, 42)))
    last = rows[-1]
    return {"epoch": last.get("epoch"), "train_loss_wasserstein": fnum(last.get("train_loss_wasserstein"))}


def main():
    od = os.path.join(HERE, "out", "R10"); mp = os.path.join(od, "TABLE_WK3.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    cj = {a: json.load(open(os.path.join(HERE, "out", a, "compare.json"))) for a in (REF, ARM)}
    for a in (REF, ARM):
        if cj[a].get("state") != "COMPLETE":
            print(f"refused: the {a} comparison is {cj[a].get('state')}"); return 1
    J = {"reference": REF, "arm": ARM, "rule": {"MAP_TOL": MAP_TOL, "DEC_TOL": DEC_TOL}, "cells": {}, "datasets": {}, "candidacy": {}, "mechanism_reported_only": {}}
    f4 = lambda v: "NA" if v is None else f"{v:.4f}"; e3 = lambda v: "NA" if v is None else f"{v:.3e}"; d4 = lambda v: "NA" if v is None else f"{v:+.4f}"
    CS = _load("compare_step"); B = CS.B
    L = ["# Stage V8 round 10 — WK3 (CPD + lambda_wasserstein .45) vs CPD, seed 42", "",
         "plan_W_diagnosis_20261125.md v2 section 3. Final global-first DNA, existing scorers, validation rows only; one seed, one k. "
         "Seed-extension candidate table against CPD seed 42; not a test, not an adoption, not a contribution claim. The CURRENT-referenced "
         "screen stays in out/WK3/COMPARE.md.", "",
         "## Per dataset x axis (CPD / WK3)", "",
         "| dataset | axis | E1 | precision | U1 | decoding AP | coverage |", "|---|---|---|---|---|---|---|"]
    for g in G:
        rc = cj[REF]["readings"][g]; ra = cj[ARM]["readings"][g]
        assert rc["CURRENT"]["42"] == ra["CURRENT"]["42"], f"{g}: the two comparisons hold different CURRENT seed-42 readings"
        R = {REF: rc[REF], ARM: ra[ARM]}
        J["cells"][g] = [{a: cell(R[a], i) for a in (REF, ARM)} for i in range(4)]
        J["datasets"][g] = {a: dataset_row(R[a]) for a in (REF, ARM)}
        for i in range(4):
            x = J["cells"][g][i]
            L.append(f"| {g} | {AXN[i]} | " + " | ".join(" / ".join((e3 if k == "U1" else f4)(x[a][k]) for a in (REF, ARM)) for k in ("E1", "prec", "U1", "dec", "cov")) + " |")
    L += ["", "## Per dataset (CPD / WK3)", "", "| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 |", "|---|---|---|---|---|---|"]
    for g in G:
        d = J["datasets"][g]
        L.append(f"| {g} | " + " | ".join(" / ".join((e3 if k in ("pair", "nolabel") else f4)(d[a][k]) for a in (REF, ARM)) for k in ("mAP", "U_over_N", "pair", "nolabel", "S4")) + " |")
    L += ["", "## Seed-extension candidate items (WK3 vs CPD)", "",
          "| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CPD − .01 | no-label ≤ CPD | mAP@R ≥ CPD − .008 | items |", "|---|---|---|---|---|---|---|"]
    for g in G:
        r = candidacy_one(J["cells"][g], J["datasets"][g]); J["candidacy"][g] = r
        na = lambda v: "NA" if v is None else str(v)
        L.append(f"| {g} | {r['prec_up']} (NA {r['prec_na']}) | {r['E1_not_down']} (NA {r['E1_na']}) | {na(r['dec_ok'])} ({f4(r['mean_dec'][0])} → {f4(r['mean_dec'][1])}) | "
                 f"{na(r['nolabel_ok'])} | {na(r['mAP_ok'])} ({d4(r['mAP_delta'])}) | {'met' if r['items_met'] else 'not met'} |")
    c = candidacy(J["candidacy"]); J["candidacy"]["summary"] = c
    L.append(f"| all | items met on {c['datasets_met']} / 3 → seed-extension candidate: {c['seed_extension_candidate']} | | | | | |")
    L += ["", "## Mechanism (reported only, never counted)", "", "| dataset | final epoch | train Wasserstein CPD / WK3 (unweighted) |", "|---|---|---|"]
    for g in G:
        m = {a: final_w(B, g, a) for a in (REF, ARM)}; J["mechanism_reported_only"][g] = m
        L.append(f"| {g} | {m[ARM]['epoch']} | {f4(m[REF]['train_loss_wasserstein'])} / {f4(m[ARM]['train_loss_wasserstein'])} |")
    L += [""]
    os.makedirs(od, exist_ok=True)
    json.dump(J, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
