"""VB2D0 SR table (2026-11-27; contract VB2D0_SCORING_PRENOTE_20261127.md 144c1653). Reads the six stored paired scorings
(<ds>_VB2D0_vs_VB2_s42.json primary, <ds>_VB2D0_vs_FZ_s42.json secondary; ds = coco, nus, flickr) and the verify records; recomputes no
score. The interval / count helpers are the accepted stageSR/tcsr/tcsr_table.py functions, imported from their pinned path unchanged
(ci_mark: ▲ / ○ / ▼ from the exact ends of the scorer's paired bootstrap interval, uncorrected; pair_metrics: E1 / U1 / precision / lift
from validated integer counts).
Fixed rows: A-layer AP per axis (COCO O, O-p (sensitivity), A, L; NUS / Flickr object, scene); own-slot AP (COCO slot1/O, slot3/A,
slot4/L; NUS / Flickr slot1/object, slot4/scene); own-slot pair metrics as point values with supports; coverage per axis. Flickr is
provisional: shown, excluded from every reading. Shared meaning (E1 / precision / lift) and unshared collisions (U1, lower is better)
are separate columns; there is no composite. Single seed, descriptive; not an adoption gate; the D-a / D-b 0/3 verdicts stand; every
comparison carries the G1V16 scope (one Flickr 2-epoch bitwise reproduction of VB2 on the current tree).
Usage: vb2d0_sr_table.py --score_dir DIR --verify_dir DIR --out VB2D0_SR_TABLE.md"""
import argparse
import importlib.util
import json
import os
import sys

TCSR_TABLE = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/tcsr_table.py"
_spec = importlib.util.spec_from_file_location("tcsr_table_pinned", TCSR_TABLE)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
TableError = T.TableError

DATASETS = ("coco", "nus", "flickr")
AXES = {"coco": ("O", "O-p", "A", "L"), "nus": ("object", "scene"), "flickr": ("object", "scene")}
OWN = {"coco": (("slot1", "O"), ("slot3", "A"), ("slot4", "L")), "nus": (("slot1", "object"), ("slot4", "scene")),
       "flickr": (("slot1", "object"), ("slot4", "scene"))}
CONTRASTS = (("VB2", "primary"), ("FZ", "secondary"))
PROVISIONAL = {"flickr"}
NEW = "VB2D0_s42"
SCOPE = ("G1V16 scope: the VB2 Flickr s42 epochs 0-1 smoke was reproduced bit for bit on the current tree (18/18); this does not by "
         "itself establish equivalence for COCO / NUS or over the full 44 / 9 / 9 epochs.")


def load_score(score_dir, ds, comp):
    p = os.path.join(score_dir, f"{ds}_VB2D0_vs_{comp}_s42.json")
    r = json.load(open(p))
    if r.get("dataset") != ds:
        raise TableError(f"{p}: dataset {r.get('dataset')!r}")
    if not (r.get("population_check") or {}).get("same_rows_same_order"):
        raise TableError(f"{p}: population check not passed")
    for m in (NEW, f"{comp}_s42"):
        if m not in r.get("models", {}):
            raise TableError(f"{p}: model {m} missing")
    if NEW not in r.get(f"bootstrap_vs_{comp}_s42", {}):
        raise TableError(f"{p}: no bootstrap of {NEW} vs {comp}_s42")
    return p, r


def ci_row(r, comp, key, val):
    b = r[f"bootstrap_vs_{comp}_s42"][NEW][key]
    mark, why = T.ci_mark(b)
    return {"new": val(NEW), "ref": val(f"{comp}_s42"), "n": b["n"], "diff": b.get("diff"), "lo": b.get("lo"), "hi": b.get("hi"),
            "mark": mark, "na_reason": why}


def build(score_dir, verify_dir):
    res = {"datasets": {}, "verify": {}, "scope": SCOPE}
    for f in sorted(os.listdir(verify_dir)):
        if f.endswith("_verify.json"):
            v = json.load(open(os.path.join(verify_dir, f)))
            res["verify"][v["name"]] = {"pass": v["pass"], "values": v["values"]}
    if not res["verify"] or not all(v["pass"] for v in res["verify"].values()):
        raise TableError("a verify record is missing or did not pass")
    for ds in DATASETS:
        dsr = {"provisional": ds in PROVISIONAL, "contrasts": {}}
        for comp, role in CONTRASTS:
            p, r = load_score(score_dir, ds, comp)
            M = r["models"]
            c = {"role": role, "input": p, "n_query": M[NEW]["n_query"], "n_gallery": M[NEW]["n_gallery"], "A": {}, "B": {}, "pairs": {},
                 "coverage": {}}
            for ax in AXES[ds]:
                c["A"][ax] = ci_row(r, comp, f"A/{ax}/ap", lambda m, ax=ax: M[m]["A"][ax]["ap"])
                c["coverage"][ax] = {m: M[m]["coverage"][ax]["coverage"] for m in (NEW, f"{comp}_s42")}
            for sl, ax in OWN[ds]:
                c["B"][f"{sl}/{ax}"] = ci_row(r, comp, f"B/{sl}/{ax}/ap", lambda m, k=f"{sl}/{ax}": M[m]["B"][k]["ap"])
                pm_new, pm_ref = T.pair_metrics(M[NEW]["pairs"][f"{sl}/{ax}"]), T.pair_metrics(M[f"{comp}_s42"]["pairs"][f"{sl}/{ax}"])
                c["pairs"][f"{sl}/{ax}"] = {"new": pm_new, "ref": pm_ref,
                                           "delta": {k: (None if pm_new[k] is None or pm_ref[k] is None else pm_new[k] - pm_ref[k])
                                                     for k in ("E1", "U1", "precision", "lift")}}
            dsr["contrasts"][comp] = c
        res["datasets"][ds] = dsr
    return res


def ci_cell(x):
    if x["mark"] == "NA":
        return f"{T.fmt(x['new'])} / {T.fmt(x['ref'])} / NA ({x['na_reason']})"
    return f"{T.fmt(x['new'])} / {T.fmt(x['ref'])} / {T.dfmt(x['diff'])} [{T.dfmt(x['lo'])}, {T.dfmt(x['hi'])}] {x['mark']} (n={x['n']})"


def write_md(res, out):
    L = ["# VB2D0 SR — VB2D0 (suffix weight decay 0) vs VB2 (primary) and FZ (secondary), seed 42, fixed endpoints", "",
         "Descriptive, single seed; not an adoption gate; the D-a / D-b 0/3 verdicts and every earlier failed gate stand. "
         "▲ / ○ / ▼ = the exact ends of the scorer's paired bootstrap interval (uncorrected, exploratory). "
         "Pair metrics are POINT values from validated integer counts (signs only). Shared meaning (E1 / precision / lift) and "
         "unshared collisions (U1; lower is better) are read separately; neither substitutes for the other.", "", SCOPE, "",
         "## Verify gates (every extraction)", "", "| entry | gate | legacy mAP@R (extraction) | compat |", "|---|---|---|---|"]
    for k, v in res["verify"].items():
        L.append(f"| {k} | {'pass' if v['pass'] else 'FAIL'} | {v['values'].get('legacy_in_extraction')} | {v['values'].get('sr_compat')} |")
    for ds, dsr in res["datasets"].items():
        L += ["", f"## {ds.upper()}" + (" — PROVISIONAL (shown, excluded from every reading)" if dsr["provisional"] else "")]
        for comp, c in dsr["contrasts"].items():
            L += ["", f"### VB2D0 − {comp} ({c['role']}); n_query {c['n_query']}, n_gallery {c['n_gallery']}", "",
                  "| layer | axis / slot | VB2D0 / " + comp + " / Δ [lo, hi] (n) |", "|---|---|---|"]
            for ax, x in c["A"].items():
                L.append(f"| A AP | {ax}{' (sensitivity)' if ax == 'O-p' else ''} | {ci_cell(x)} |")
            for k, x in c["B"].items():
                L.append(f"| B own-slot AP | {k} | {ci_cell(x)} |")
            L += ["", "| own slot | E1 (Δ) | precision (Δ) | lift (Δ) | U1 (Δ; lower is better) | supports VB2D0 S/E/J · " + comp + " S/E/J |",
                  "|---|---|---|---|---|---|"]
            for k, p in c["pairs"].items():
                n, r, d = p["new"], p["ref"], p["delta"]
                cell = lambda m: f"{T.fmt(n[m])} / {T.fmt(r[m])} ({T.dfmt(d[m])}, {T.sign_mark(d[m])})"  # noqa: E731
                L.append(f"| {k} | {cell('E1')} | {cell('precision')} | {cell('lift')} | {cell('U1')} | "
                         f"{n['counts']['S']}/{n['counts']['E']}/{n['counts']['J']} · {r['counts']['S']}/{r['counts']['E']}/{r['counts']['J']} |")
            L += ["", "| axis | coverage VB2D0 / " + comp + " |", "|---|---|"]
            for ax, cv in c["coverage"].items():
                L.append(f"| {ax} | {T.fmt(cv['VB2D0_s42'])} / {T.fmt(cv[f'{comp}_s42'])} |")
    open(out, "x").write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--score_dir", required=True)
    ap.add_argument("--verify_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        res = build(a.score_dir, a.verify_dir)
        write_md(res, a.out)
        with open(os.path.splitext(a.out)[0] + ".json", "x") as f:
            json.dump(res, f, indent=1)
    except (TableError, OSError, KeyError, ValueError) as ex:
        print(f"[vb2d0-sr-table] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1
    print(f"[vb2d0-sr-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
