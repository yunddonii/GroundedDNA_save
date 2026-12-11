"""TCSR table: TC vs matched v6 base on the SR COCO population, seeds 42 / 43 / 44. Reads only the three sr_score outputs
(coco_TC_vs_BASE_s<seed>.json, paired bootstrap vs BASE_s<seed>) and the seven verify records; recomputes no score.

Pre-registered reading (fixed before any score exists; descriptive, not an adoption gate):
  - per seed, TC - BASE with the scorer's paired bootstrap interval (1000 resamples, seed 0, uncorrected):
      ▲ lower end > 0, ○ interval contains 0, ▼ upper end < 0 (from the exact ends);
    for A-layer AP (O, O-p, A, L) and B-layer own-slot AP (slot1/O, slot3/A, slot4/L);
  - own-slot pair metrics per arm: E1 (= recall), precision, lift, U1 (derived = (E - TP) / (J - S) from the stored supports:
    S share&judged, E equal&judged, TP = recall*S, J judged); TC - BASE sign per seed (no interval: the scorer stores none);
  - across seeds: "consistent increase" = ▲ in 3/3 seeds, "consistent decrease" = ▼ in 3/3, otherwise "mixed";
    for pair metrics the same with signs.
  Scope: COCO only, v6 base (not CURRENT), single change (dynamic-tau caption space raw -> centred) but trained from
  different, unrecorded source snapshots (10-22 vs 10-28); SR is the reference human-label evaluation, not a test split.
Usage: tcsr_table.py --score_dir DIR --verify_dir DIR --out TCSR_TABLE.md
"""
import argparse
import json
import os
import sys

SEEDS = (42, 43, 44)
A_AXES = ("O", "O-p", "A", "L")
OWN = (("slot1", "O"), ("slot3", "A"), ("slot4", "L"))


def cls(d):
    return "▲" if d["lo"] > 0 else ("▼" if d["hi"] < 0 else "○")


def u1(p):
    S, E, J = p["recall_support"], p["precision_support"], p["base_support"]
    if None in (p.get("recall"), p.get("precision")) or J - S <= 0:
        return None
    tp = p["recall"] * S
    return (E - tp) / (J - S)


def fmt(x, nd=4):
    return "NA" if x is None else f"{x:.{nd}f}"


def dfmt(x):
    return "NA" if x is None else f"{x:+.4f}"


def label(marks):
    if all(m == "▲" for m in marks):
        return "consistent increase"
    if all(m == "▼" for m in marks):
        return "consistent decrease"
    return "mixed"


def sign_mark(x):
    return "NA" if x is None else ("+" if x > 0 else ("−" if x < 0 else "0"))


def build(score_dir, verify_dir):
    S, rows = {}, {"A": {}, "B": {}, "P": {}}
    for s in SEEDS:
        r = json.load(open(os.path.join(score_dir, f"coco_TC_vs_BASE_s{s}.json")))
        if not (r.get("population_check") or {}).get("same_rows_same_order"):
            raise SystemExit(f"[tcsr-table] seed {s}: population check not passed")
        S[s] = r
    for ax in A_AXES:
        rows["A"][ax] = []
        for s in SEEDS:
            r = S[s]; b = r[f"bootstrap_vs_BASE_s{s}"][f"TC_s{s}"][f"A/{ax}/ap"]
            rows["A"][ax].append({"seed": s, "TC": r["models"][f"TC_s{s}"]["A"][ax]["ap"],
                                  "BASE": r["models"][f"BASE_s{s}"]["A"][ax]["ap"], "n": b["n"], "diff": b["diff"],
                                  "lo": b["lo"], "hi": b["hi"], "mark": cls(b)})
    for sl, ax in OWN:
        k = f"{sl}/{ax}"
        rows["B"][k], rows["P"][k] = [], []
        for s in SEEDS:
            r = S[s]; b = r[f"bootstrap_vs_BASE_s{s}"][f"TC_s{s}"][f"B/{k}/ap"]
            rows["B"][k].append({"seed": s, "TC": r["models"][f"TC_s{s}"]["B"][k]["ap"],
                                 "BASE": r["models"][f"BASE_s{s}"]["B"][k]["ap"], "n": b["n"], "diff": b["diff"],
                                 "lo": b["lo"], "hi": b["hi"], "mark": cls(b)})
            pt, pb = r["models"][f"TC_s{s}"]["pairs"][k], r["models"][f"BASE_s{s}"]["pairs"][k]
            row = {"seed": s}
            for name, f in (("E1", lambda p: p["recall"]), ("U1", u1), ("precision", lambda p: p["precision"]),
                            ("lift", lambda p: p["lift"])):
                a, c = f(pt), f(pb)
                row[name] = {"TC": a, "BASE": c, "diff": None if a is None or c is None else a - c}
            row["supports"] = {"TC": {x: pt[x] for x in ("recall_support", "precision_support", "base_support")},
                               "BASE": {x: pb[x] for x in ("recall_support", "precision_support", "base_support")}}
            rows["P"][k].append(row)
    ver = {}
    for f in sorted(os.listdir(verify_dir)):
        if f.endswith("_verify.json"):
            v = json.load(open(os.path.join(verify_dir, f)))
            ver[v["name"]] = {"pass": v["pass"], "values": v["values"], "report": v["report"]}
    return {"rows": rows, "verify": ver,
            "inputs": {f"s{s}": {"path": os.path.join(score_dir, f"coco_TC_vs_BASE_s{s}.json")} for s in SEEDS}}


def write_md(res, out):
    L = ["# TCSR — TC (centred dynamic-tau caption space) vs matched v6 base, SR COCO, seeds 42 / 43 / 44", "",
         "Descriptive; not an adoption gate. TC − BASE; ▲ / ○ / ▼ from the exact ends of the scorer's paired bootstrap "
         "interval (uncorrected). v6 base (10-22) vs TC (10-28) were trained from different, unrecorded source snapshots.", "",
         "## A layer — whole-code AP", "", "| axis | s42 TC / BASE / Δ [lo, hi] | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for ax, rr in res["rows"]["A"].items():
        cells = [f"{fmt(x['TC'])} / {fmt(x['BASE'])} / {x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] {x['mark']}" for x in rr]
        L.append(f"| {ax} | " + " | ".join(cells) + f" | {label([x['mark'] for x in rr])} |")
    L += ["", "## B layer — own-slot AP", "", "| slot / axis | s42 | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for k, rr in res["rows"]["B"].items():
        cells = [f"{fmt(x['TC'])} / {fmt(x['BASE'])} / {x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] {x['mark']}" for x in rr]
        L.append(f"| {k} | " + " | ".join(cells) + f" | {label([x['mark'] for x in rr])} |")
    L += ["", "## Own-slot pair metrics (point values; U1 derived from stored supports)", "",
          "| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs |", "|---|---|---|---|---|---|"]
    for k, rr in res["rows"]["P"].items():
        for name in ("E1", "U1", "precision", "lift"):
            cells = [f"{fmt(x[name]['TC'])} / {fmt(x[name]['BASE'])} ({dfmt(x[name]['diff'])})" for x in rr]
            L.append(f"| {k} | {name} | " + " | ".join(cells) + " | " + "".join(sign_mark(x[name]["diff"]) for x in rr) + " |")
    L += ["", "## Extraction checks", "", "| entry | gate pass | legacy (extraction) | compat | report |", "|---|---|---|---|---|"]
    for n, v in res["verify"].items():
        L.append(f"| {n} | {v['pass']} | {fmt(v['values']['legacy_in_extraction'], 6)} | {fmt(v['values']['sr_compat'], 6)} | "
                 f"{json.dumps(v['report'], ensure_ascii=False)[:160]} |")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--score_dir", required=True)
    ap.add_argument("--verify_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcsr-table] {a.out} exists", file=sys.stderr)
        return 1
    res = build(a.score_dir, a.verify_dir)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    write_md(res, a.out)
    print(f"[tcsr-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
