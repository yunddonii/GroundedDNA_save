"""TCX SR table for ONE dataset and ONE endpoint: TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44. Every computation rule is
stageSR/tcsr/tcsr_table.py v2 (imported unchanged: ci_mark / ci_row, pair_counts / pair_metrics with the integer-count checks,
labels); only the dataset's axes and the score-file names are dataset-aware here. Descriptive; the verdict is tcx_verdict.py.
  coco   : A layer O, O-p, A, L; own slot slot1/O, slot3/A, slot4/L
  nus    : A layer object, scene; own slot slot1/object, slot4/scene
  flickr : same as nus, PROVISIONAL (reported only)
Usage: tcx_table.py --dataset DS --epoch EP --score_dir DIR --verify_dir DIR --out TABLE.md   (also writes TABLE.json)"""
import argparse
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


def score_path(score_dir, ds, s):
    return os.path.join(score_dir, f"{ds}_TC_vs_BASE_s{s}.json")


def build(ds, score_dir, verify_dir):
    S, rows = {}, {"A": {}, "B": {}, "P": {}}
    for s in SEEDS:
        r = json.load(open(score_path(score_dir, ds, s)))
        if not (r.get("population_check") or {}).get("same_rows_same_order"):
            raise TT.TableError(f"{ds} seed {s}: population check not passed")
        S[s] = r
    for ax in A_AXES[ds]:
        rows["A"][ax] = [TT.ci_row(S[s], s, f"A/{ax}/ap", lambda m, s=s, ax=ax: S[s]["models"][m]["A"][ax]["ap"]) for s in SEEDS]
    for sl, ax in OWN[ds]:
        k = f"{sl}/{ax}"
        rows["B"][k] = [TT.ci_row(S[s], s, f"B/{k}/ap", lambda m, s=s, k=k: S[s]["models"][m]["B"][k]["ap"]) for s in SEEDS]
        rows["P"][k] = []
        for s in SEEDS:
            mt = TT.pair_metrics(S[s]["models"][f"TC_s{s}"]["pairs"][k])
            mb = TT.pair_metrics(S[s]["models"][f"BASE_s{s}"]["pairs"][k])
            row = {"seed": s, "counts": {"TC": mt["counts"], "BASE": mb["counts"]}}
            for name in ("E1", "U1", "precision", "lift"):
                a, c = mt[name], mb[name]
                row[name] = {"TC": a, "BASE": c, "diff": None if a is None or c is None else a - c}
            rows["P"][k].append(row)
    ver = {}
    for f in sorted(os.listdir(verify_dir)):
        if f.endswith("_verify.json"):
            v = json.load(open(os.path.join(verify_dir, f)))
            ver[v["name"]] = {"pass": v["pass"], "values": v["values"], "report": v["report"]}
    return {"dataset": ds, "rows": rows, "verify": ver, "inputs": {f"s{s}": {"path": score_path(score_dir, ds, s)} for s in SEEDS}}


def write_md(res, out, ds, epoch):
    role = "PRIMARY endpoint" if epoch == PRIMARY[ds] else ("LONG endpoint (separately pre-registered)" if epoch == 59 else "early endpoint (descriptive)")
    prov = " Flickr axes are PROVISIONAL (reported only)." if ds == "flickr" else ""
    L = [f"# TCX SR {ds} e{epoch:03d} — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44", "",
         f"{role}. TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), "
         f"UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance.{prov} The verdict is tcx_verdict.py.", "",
         "## A layer — whole-code AP", "", "| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for ax, rr in res["rows"]["A"].items():
        L.append(f"| {ax} | " + " | ".join(TT.ci_cell(x) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## B layer — own-slot AP", "", "| slot / axis | s42 | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for k, rr in res["rows"]["B"].items():
        L.append(f"| {k} | " + " | ".join(TT.ci_cell(x) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## Own-slot pair metrics — POINT values from validated integer counts (no interval)", "",
          "A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.", "",
          "| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |", "|---|---|---|---|---|---|---|"]
    for k, rr in res["rows"]["P"].items():
        for name in ("E1", "U1", "precision", "lift"):
            cells = [f"{TT.fmt(x[name]['TC'])} / {TT.fmt(x[name]['BASE'])} ({TT.dfmt(x[name]['diff'])})" for x in rr]
            signs = [TT.sign_mark(x[name]["diff"]) for x in rr]
            L.append(f"| {k} | {name} | " + " | ".join(cells) + f" | {''.join(signs)} | {TT.sign_label(signs)} |")
        sup = [f"s{x['seed']} TC S/E/J {x['counts']['TC']['S']}/{x['counts']['TC']['E']}/{x['counts']['TC']['J']}, "
               f"BASE {x['counts']['BASE']['S']}/{x['counts']['BASE']['E']}/{x['counts']['BASE']['J']}" for x in rr]
        L.append(f"| {k} | supports | " + " | ".join(sup) + " | | |")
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcx-table] {a.out} exists", file=sys.stderr)
        return 1
    try:
        res = build(a.dataset, a.score_dir, a.verify_dir)
        res["epoch"] = a.epoch
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False, allow_nan=False)
        write_md(res, a.out, a.dataset, a.epoch)
    except (TT.TableError, OSError, KeyError, ValueError) as e:
        print(f"[tcx-table] refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[tcx-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
