"""Stage BB (2026-11-25; plan_backbone_adaptation_20261125.md v2.1 section 6): VB2 (vision blocks 10-11 trained) vs FZ (same path, frozen),
seed 42. No model forward. Readings from the five scorers' outputs under stageBB/out/<ARM>/ through the stageV7 readers (summarize_u2: near /
dec / coll / mid / s4), the SAME definitions the stageV8 tables use. The seed-extension candidate rule is the tested function
stageV8/table_wk3.candidacy_one (its reference slot receives FZ, its arm slot VB2), so no second copy of the rule exists.
FZ vs CPD is reported separately (path effect, not a verdict); the Flickr near / E1 / precision readings of FZ and CPD use different cohorts
(no extra DB rows for the prefix arms) and are therefore not shown side by side. Writes out/TABLE_BB_DA.md + .json once."""
import importlib.machinery, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V8 = os.path.join(TD, "stageV8")
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene")


def _load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, path); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, ld)); ld.exec_module(m); return m


def readings(B, arm, g):
    """Same reading dict as stageV8 compare.json (its near keys are the JSON strings '0'..'3'; the reader returns ints)."""
    n = B.near(arm, g, 42)
    return {"near": None if n is None else {str(k): v for k, v in n.items()}, "dec": B.dec(arm, g, 42), "coll": B.coll(arm, g, 42),
            "mAP": B.mid(arm, g, 42), "S4": B.s4(arm, g, 42)}


def main():
    mp = os.path.join(HERE, "out", "TABLE_BB_DA.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    B = _load("summarize_u2_for_bb", os.path.join(TD, "stageV7", "summarize_u2.py")); B.OUT = os.path.join(HERE, "out")
    T = _load("table_wk3_rule", os.path.join(V8, "table_wk3.py"))
    cpd = json.load(open(os.path.join(V8, "out", "CPD", "compare.json")))
    assert cpd.get("state") == "COMPLETE"
    f4 = lambda v: "NA" if v is None else f"{v:.4f}"; e3 = lambda v: "NA" if v is None else f"{v:.3e}"; d4 = lambda v: "NA" if v is None else f"{v:+.4f}"
    J = {"cells": {}, "datasets": {}, "candidacy": {}, "fz_vs_cpd": {}}
    L = ["# Stage BB D-a — VB2 (CLIP vision blocks 10-11 trained) vs FZ (same prefix path, frozen), seed 42", "",
         "plan_backbone_adaptation_20261125.md v2.1. Final global-first DNA, existing scorers, validation rows only; one seed. "
         "Seed-extension candidate table against FZ (the direct control); not a test, not an adoption, not a contribution claim. "
         "Flickr near / E1 / precision: no extra DB rows (same cohort for FZ and VB2 only).", "",
         "## Per dataset x axis (FZ / VB2)", "", "| dataset | axis | E1 | precision | U1 | decoding AP | coverage |", "|---|---|---|---|---|---|---|"]
    for g in G:
        R = {"FZ": readings(B, "FZ", g), "VB2": readings(B, "VB2", g)}
        for a in R:
            assert all(R[a][k] is not None for k in ("near", "dec", "coll", "mAP")), (a, g)
        cells = [{T.REF: T.cell(R["FZ"], i), T.ARM: T.cell(R["VB2"], i)} for i in range(4)]
        ds = {T.REF: T.dataset_row(R["FZ"]), T.ARM: T.dataset_row(R["VB2"])}
        J["cells"][g] = [{"FZ": c[T.REF], "VB2": c[T.ARM]} for c in cells]; J["datasets"][g] = {"FZ": ds[T.REF], "VB2": ds[T.ARM]}
        for i, c in enumerate(cells):
            L.append(f"| {g} | {AXN[i]} | " + " | ".join(" / ".join((e3 if k == "U1" else f4)(c[a][k]) for a in (T.REF, T.ARM)) for k in ("E1", "prec", "U1", "dec", "cov")) + " |")
        J["candidacy"][g] = T.candidacy_one(cells, ds)
        c = cpd["readings"][g]["CPD"]
        J["fz_vs_cpd"][g] = {"mAP": [ds[T.REF]["mAP"], T.fnum(c["mAP"])], "nolabel": [ds[T.REF]["nolabel"], T.fnum(c["coll"]["unrelated_pair_collision"])],
                             "mean_dec": [sum(x[T.REF]["dec"] for x in cells) / 4, sum(T.fnum(c["dec"]["AP"][i]) for i in range(4)) / 4]}
    L += ["", "## Per dataset (FZ / VB2)", "", "| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 |", "|---|---|---|---|---|---|"]
    for g in G:
        d = J["datasets"][g]
        L.append(f"| {g} | " + " | ".join(" / ".join((e3 if k in ("pair", "nolabel") else f4)(d[a][k]) for a in ("FZ", "VB2")) for k in ("mAP", "U_over_N", "pair", "nolabel", "S4")) + " |")
    L += ["", "## Seed-extension candidate items (VB2 vs FZ; rule = stageV8/table_wk3.candidacy_one)", "",
          "| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ FZ − .01 | no-label ≤ FZ | mAP@R ≥ FZ − .008 | items |", "|---|---|---|---|---|---|---|"]
    for g in G:
        r = J["candidacy"][g]; na = lambda v: "NA" if v is None else str(v)
        L.append(f"| {g} | {r['prec_up']} (NA {r['prec_na']}) | {r['E1_not_down']} (NA {r['E1_na']}) | {na(r['dec_ok'])} ({f4(r['mean_dec'][0])} → {f4(r['mean_dec'][1])}) | "
                 f"{na(r['nolabel_ok'])} | {na(r['mAP_ok'])} ({d4(r['mAP_delta'])}) | {'met' if r['items_met'] else 'not met'} |")
    s = T.candidacy(J["candidacy"]); J["candidacy"]["summary"] = s
    L.append(f"| all | items met on {s['datasets_met']} / 3 → seed-extension candidate: {s['seed_extension_candidate']} | | | | | |")
    L += ["", "## FZ vs historical CPD (path effect of the prefix input; reported only, not a verdict)", "", "| dataset | mAP@R FZ / CPD | mean decoding AP FZ / CPD | no-label collision FZ / CPD |", "|---|---|---|---|"]
    for g in G:
        x = J["fz_vs_cpd"][g]
        L.append(f"| {g} | {f4(x['mAP'][0])} / {f4(x['mAP'][1])} | {f4(x['mean_dec'][0])} / {f4(x['mean_dec'][1])} | {e3(x['nolabel'][0])} / {e3(x['nolabel'][1])} |")
    L += [""]
    json.dump(J, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
