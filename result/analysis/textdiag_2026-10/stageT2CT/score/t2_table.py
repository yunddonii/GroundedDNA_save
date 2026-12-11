"""T2CT SR table for ONE family, ONE dataset and ONE endpoint: the T2 arm vs its own base arm (CURT2 vs CURB, or CPDT2 vs CPDB),
seeds 42 / 43 / 44. Copy of stageTCX/score/tcx_table.py with the arm names as parameters (--t2 / --base; with TC / BASE it reproduces
the TCX table rows exactly) and, with --near_dir, the near-sharing rows N (own-slot Hamming <= 1, from t2_near.py JSONs whose gates
passed), with --own_other the own - other advantage rows O (from the paired sr_score run's _perquery.npz), and only the verify records
of its own family / dataset / epoch / seeds (+ --ctrl at P). (supervision 68 T2S-TABLE-ARMS / T2S-REPORT-FAMILY / T2S-REPORT-OWNOTHER)
The CI rows use an arm-aware copy of tcsr_table.ci_row / ci_cell (same ci_mark rule; tcsr_table itself unchanged).
own - other (fixed before any T2 result): per query, own = the own slot's B-layer AP@R for the axis, other = the mean of the OTHER THREE
local slots' APs (slots 1-4 except own; the global slot 0 excluded), a query with any undefined value is excluded; advantage = own -
other; T2 - base paired query bootstrap (sr_metrics.paired_bootstrap, 1000 resamples, seed 0, uncorrected). Descriptive; not a gate.
Diff: t2_table_vs_tcx.diff. Original header follows.
TCX SR table for ONE dataset and ONE endpoint, seeds 42 / 43 / 44. Every computation rule is
stageSR/tcsr/tcsr_table.py v2 (imported unchanged: ci_mark / ci_row, pair_counts / pair_metrics with the integer-count checks,
labels); only the dataset's axes and the score-file names are dataset-aware here. Descriptive; the verdict is tcx_verdict.py.
  coco   : A layer O, O-p, A, L; own slot slot1/O, slot3/A, slot4/L
  nus    : A layer object, scene; own slot slot1/object, slot4/scene
  flickr : same as nus, PROVISIONAL (reported only)
Usage: t2_table.py --dataset DS --epoch EP --t2 NAME --base NAME --score_dir DIR --verify_dir DIR [--ctrl NAME] [--near_dir DIR]
                   [--own_other] --out TABLE.md"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr")
import tcsr_table as TT  # noqa: E402  (unchanged, pinned)

SEEDS = (42, 43, 44)
A_AXES = {"coco": ("O", "O-p", "A", "L"), "nus": ("object", "scene"), "flickr": ("object", "scene")}
OWN = {"coco": (("slot1", "O"), ("slot3", "A"), ("slot4", "L")), "nus": (("slot1", "object"), ("slot4", "scene")),
       "flickr": (("slot1", "object"), ("slot4", "scene"))}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def score_path(score_dir, ds, s, t2="TC", base="BASE"):
    return os.path.join(score_dir, f"{ds}_{t2}_vs_{base}_s{s}.json")


def ci_row(r, s, key, model_val, t2="TC", base="BASE"):
    """arm-aware copy of tcsr_table.ci_row: same mark (TT.ci_mark); the row keys are the arm names (TC / BASE -> the TCX row)."""
    b = r[f"bootstrap_vs_{base}_s{s}"][f"{t2}_s{s}"][key]
    mark, why = TT.ci_mark(b)
    return {"seed": s, t2: model_val(f"{t2}_s{s}"), base: model_val(f"{base}_s{s}"), "n": b["n"], "diff": b.get("diff"),
            "lo": b.get("lo"), "hi": b.get("hi"), "mark": mark, "na_reason": why}


def ci_cell(x, t2="TC", base="BASE"):
    """arm-aware copy of tcsr_table.ci_cell."""
    if x["mark"] == "NA":
        return f"{TT.fmt(x[t2])} / {TT.fmt(x[base])} / NA ({x['na_reason']})"
    return f"{TT.fmt(x[t2])} / {TT.fmt(x[base])} / {x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] {x['mark']} (n={x['n']})"


def expected_verify(ds, ep, t2, base, ctrl):
    names = [f"{a}_{ds}_s{s}_e{ep:03d}" for a in (base, t2) for s in SEEDS]
    if ctrl and ep == PRIMARY[ds]:
        names.append(f"{ctrl}_{ds}_s42_e{ep:03d}")
    return names


def own_other_rows(score_dir, ds, t2, base):
    import numpy as np
    sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR")
    import sr_metrics as SM
    rows = {}
    for sl, ax in OWN[ds]:
        m, k = int(sl[4:]), f"{sl}/{ax}"
        rows[k] = []
        for s in SEEDS:
            p = os.path.splitext(score_path(score_dir, ds, s, t2, base))[0] + "_perquery.npz"
            z = np.load(p)

            def adv(arm):
                own = z[f"{arm}_s{s}::B/slot{m}/{ax}/ap"]
                oth = np.stack([z[f"{arm}_s{s}::B/slot{j}/{ax}/ap"] for j in (1, 2, 3, 4) if j != m]).mean(0)
                return [None if not np.isfinite(x) else float(x) for x in own - oth]
            at, ab = adv(t2), adv(base)
            b = SM.paired_bootstrap(at, ab, n_boot=1000, seed=0)
            mark, why = TT.ci_mark(b)
            rows[k].append({"seed": s, t2: SM.macro(at)[0], base: SM.macro(ab)[0], "n": b["n"], "diff": b.get("diff"), "lo": b.get("lo"),
                            "hi": b.get("hi"), "mark": mark, "na_reason": why, "perquery": [p, _sha(p)]})
    return rows


def near_path(near_dir, ds, s, t2, base):
    return os.path.join(near_dir, f"{ds}_{t2}_vs_{base}_s{s}_near.json")


def build(ds, score_dir, verify_dir, t2="TC", base="BASE", near_dir=None, ep=None, ctrl=None, own_other=False):
    S, rows = {}, {"A": {}, "B": {}, "P": {}}
    for s in SEEDS:
        r = json.load(open(score_path(score_dir, ds, s, t2, base)))
        if not (r.get("population_check") or {}).get("same_rows_same_order"):
            raise TT.TableError(f"{ds} seed {s}: population check not passed")
        S[s] = r
    for ax in A_AXES[ds]:
        rows["A"][ax] = [ci_row(S[s], s, f"A/{ax}/ap", lambda m, s=s, ax=ax: S[s]["models"][m]["A"][ax]["ap"], t2, base) for s in SEEDS]
    for sl, ax in OWN[ds]:
        k = f"{sl}/{ax}"
        rows["B"][k] = [ci_row(S[s], s, f"B/{k}/ap", lambda m, s=s, k=k: S[s]["models"][m]["B"][k]["ap"], t2, base) for s in SEEDS]
        rows["P"][k] = []
        for s in SEEDS:
            mt = TT.pair_metrics(S[s]["models"][f"{t2}_s{s}"]["pairs"][k])
            mb = TT.pair_metrics(S[s]["models"][f"{base}_s{s}"]["pairs"][k])
            row = {"seed": s, "counts": {t2: mt["counts"], base: mb["counts"]}}
            for name in ("E1", "U1", "precision", "lift"):
                a, c = mt[name], mb[name]
                row[name] = {t2: a, base: c, "diff": None if a is None or c is None else a - c}
            rows["P"][k].append(row)
    if near_dir is not None:
        rows["N"] = {}
        for sl, ax in OWN[ds]:
            k = f"{sl}/{ax}"
            rows["N"][k] = []
            for s in SEEDS:
                n = json.load(open(near_path(near_dir, ds, s, t2, base)))
                if n.get("pass") is not True or n.get("t2") != f"{t2}_s{s}" or n.get("base") != f"{base}_s{s}":
                    raise TT.TableError(f"{ds} seed {s}: near record not passed or for other arms")
                if n["score"][1] != _sha(score_path(score_dir, ds, s, t2, base)):
                    raise TT.TableError(f"{ds} seed {s}: near record names another score file")
                nt, nb = n["pairs"][k][f"{t2}_s{s}"]["near"], n["pairs"][k][f"{base}_s{s}"]["near"]
                row = {"seed": s, "counts": {t2: nt["counts"], base: nb["counts"]}}
                for name in ("E1", "U1", "precision"):
                    a, c = nt[name], nb[name]
                    row[name] = {t2: a, base: c, "diff": None if a is None or c is None else a - c}
                rows["N"][k].append(row)
    if own_other:
        rows["O"] = own_other_rows(score_dir, ds, t2, base)
    ver = {}
    for name in expected_verify(ds, ep, t2, base, ctrl):          # only this family / dataset / epoch / seeds (+ its CTRL at P)
        p = os.path.join(verify_dir, f"{name}_verify.json")
        if not os.path.isfile(p):
            raise TT.TableError(f"expected verify record missing: {name}")
        v = json.load(open(p))
        if v.get("name") != name:
            raise TT.TableError(f"verify record {p} names {v.get('name')!r}")
        ver[v["name"]] = {"pass": v["pass"], "values": v["values"], "report": v["report"]}
    return {"dataset": ds, "rows": rows, "verify": ver, "inputs": {f"s{s}": {"path": score_path(score_dir, ds, s, t2, base)} for s in SEEDS}}


def write_md(res, out, ds, epoch, t2="TC", base="BASE"):
    role = "PRIMARY endpoint" if epoch == PRIMARY[ds] else ("LONG endpoint (separately pre-registered)" if epoch == 59 else "early endpoint (descriptive)")
    prov = " Flickr axes are PROVISIONAL (reported only)." if ds == "flickr" else ""
    L = [f"# T2CT SR {ds} e{epoch:03d} — {t2} vs {base}, seeds 42 / 43 / 44", "",
         f"{role}. {t2} − {base}. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), "
         f"UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance.{prov} The verdict is t2_verdict.py.", "",
         "## A layer — whole-code AP", "", f"| axis | s42 {t2} / {base} / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for ax, rr in res["rows"]["A"].items():
        L.append(f"| {ax} | " + " | ".join(ci_cell(x, t2, base) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## B layer — own-slot AP", "", f"| slot / axis | s42 {t2} / {base} / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for k, rr in res["rows"]["B"].items():
        L.append(f"| {k} | " + " | ".join(ci_cell(x, t2, base) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    if "O" in res["rows"]:
        L += ["", "## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)", "",
              f"| slot / axis | s42 {t2} / {base} / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
        for k, rr in res["rows"]["O"].items():
            L.append(f"| {k} | " + " | ".join(ci_cell(x, t2, base) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## Own-slot pair metrics — POINT values from validated integer counts (no interval)", "",
          "A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.", "",
          f"| slot / axis | metric | s42 {t2} / {base} (Δ) | s43 | s44 | signs | 3-seed |", "|---|---|---|---|---|---|---|"]
    for k, rr in res["rows"]["P"].items():
        for name in ("E1", "U1", "precision", "lift"):
            cells = [f"{TT.fmt(x[name][t2])} / {TT.fmt(x[name][base])} ({TT.dfmt(x[name]['diff'])})" for x in rr]
            signs = [TT.sign_mark(x[name]["diff"]) for x in rr]
            L.append(f"| {k} | {name} | " + " | ".join(cells) + f" | {''.join(signs)} | {TT.sign_label(signs)} |")
        sup = [f"s{x['seed']} {t2} S/E/J {x['counts'][t2]['S']}/{x['counts'][t2]['E']}/{x['counts'][t2]['J']}, "
               f"{base} {x['counts'][base]['S']}/{x['counts'][base]['E']}/{x['counts'][base]['J']}" for x in rr]
        L.append(f"| {k} | supports | " + " | ".join(sup) + " | | |")
    if "N" in res["rows"]:
        L += ["", "## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)", "",
              "| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |", "|---|---|---|---|---|---|---|"]
        for k, rr in res["rows"]["N"].items():
            for name in ("E1", "U1", "precision"):
                cells = [f"{TT.fmt(x[name][t2])} / {TT.fmt(x[name][base])} ({TT.dfmt(x[name]['diff'])})" for x in rr]
                signs = [TT.sign_mark(x[name]["diff"]) for x in rr]
                L.append(f"| {k} | near {name} | " + " | ".join(cells) + f" | {''.join(signs)} | {TT.sign_label(signs)} |")
    L += ["", "## Extraction checks", "", "| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |", "|---|---|---|---|"]
    for n, v in res["verify"].items():
        L.append(f"| {n} | {v['pass']} | {TT.fmt(v['values']['legacy_in_extraction'], 6)} | {TT.fmt(v['values']['sr_compat'], 6)} |")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=tuple(A_AXES))
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--score_dir", required=True)
    ap.add_argument("--verify_dir", required=True)
    ap.add_argument("--t2", default="TC")
    ap.add_argument("--base", default="BASE")
    ap.add_argument("--near_dir", default=None)
    ap.add_argument("--ctrl", default=None)
    ap.add_argument("--own_other", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[t2-table] {a.out} exists", file=sys.stderr)
        return 1
    try:
        res = build(a.dataset, a.score_dir, a.verify_dir, a.t2, a.base, a.near_dir, a.epoch, a.ctrl, a.own_other)
        res["epoch"], res["t2"], res["base"] = a.epoch, a.t2, a.base
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False, allow_nan=False)
        write_md(res, a.out, a.dataset, a.epoch, a.t2, a.base)
    except (TT.TableError, OSError, KeyError, ValueError) as e:
        print(f"[t2-table] refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[t2-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
