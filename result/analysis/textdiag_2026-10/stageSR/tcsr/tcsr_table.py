"""TCSR table (v2): TC vs matched v6 base on the SR COCO population, seeds 42 / 43 / 44. Reads only the three sr_score
outputs (coco_TC_vs_BASE_s<seed>.json, paired bootstrap vs BASE_s<seed>) and the seven verify records; recomputes no score.

Pre-registered reading (fixed before any score exists; descriptive, not an adoption gate):
  - per seed, TC - BASE with the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED, exploratory
    (7 metrics x 3 seeds = 21 intervals): ▲ lower end > 0, ○ interval contains 0, ▼ upper end < 0, from the exact ends;
    NA when the scorer reports n = 0 with a null interval (reason kept). n > 0 requires finite diff / lo / hi with lo <= hi,
    otherwise the table is refused (an invalid interval is never shown as ○). Metrics: A-layer AP (O, O-p, A, L) and
    B-layer own-slot AP (slot1/O, slot3/A, slot4/L).
  - own-slot pair metrics per arm, POINT values (the scorer stores no interval for them): counts S (share & judged),
    E (equal & judged), J (judged) are validated as non-negative integers with S, E <= J; TP is recovered as an integer from
    recall * S and from precision * E (each within 1e-6 of an integer; both must give the same TP; S = 0 or E = 0 -> TP = 0);
    0 <= TP <= min(S, E) and FP = E - TP <= J - S are checked. E1 = TP / S, precision = TP / E, U1 = FP / (J - S),
    lift = precision / (S / J), each NA only when its own denominator is 0. TC - BASE signs per seed. A higher U1 is NOT an
    improvement (more unrelated sharing).
  - across seeds (descriptive summary, not seed-level joint significance): "consistent increase" = ▲ in 3/3 seeds,
    "consistent decrease" = ▼ in 3/3, "contains NA" when any seed is NA, otherwise "mixed"; pair metrics use the signs.
  Scope: COCO only, v6 base (not CURRENT). raw -> centred dynamic-tau caption space is the main RECORDED args difference;
  the arms were also trained from different, unrecorded source snapshots (10-22 vs 10-28), so no pure single-flag effect is
  claimed. Earlier failed gates stay as they are. SR is the reference human-label evaluation, not a test split.
Usage: tcsr_table.py --score_dir DIR --verify_dir DIR --out TCSR_TABLE.md
"""
import argparse
import json
import math
import os
import sys

SEEDS = (42, 43, 44)
A_AXES = ("O", "O-p", "A", "L")
OWN = (("slot1", "O"), ("slot3", "A"), ("slot4", "L"))
TOL_COUNT = 1e-6


class TableError(RuntimeError):
    pass


def _finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def ci_mark(d):
    """(mark, reason). n = 0 with a null interval -> ('NA', reason); n > 0 needs finite diff / lo / hi with lo <= hi."""
    n = d.get("n")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise TableError(f"interval n invalid: {n!r}")
    vals = {k: d.get(k) for k in ("diff", "lo", "hi")}
    if n == 0:
        if any(v is not None for v in vals.values()):
            raise TableError(f"n = 0 with a non-null interval {vals}")
        return "NA", "n = 0 (no valid query for this metric)"
    if not all(_finite_number(v) for v in vals.values()):
        raise TableError(f"n = {n} but the interval is not finite: {vals}")
    if vals["lo"] > vals["hi"]:
        raise TableError(f"reversed interval {vals}")
    return ("▲" if vals["lo"] > 0 else ("▼" if vals["hi"] < 0 else "○")), None


def _count(x, what):
    if not _finite_number(x) or x < 0 or float(x) != float(round(x)):
        raise TableError(f"{what}: not a non-negative integer count ({x!r})")
    return int(round(x))


def _tp_from(rate, support, what):
    if rate is None:
        return None
    if not _finite_number(rate) or rate < 0 or rate > 1:
        raise TableError(f"{what}: rate not finite in [0, 1] ({rate!r})")
    v = rate * support
    t = round(v)
    if abs(v - t) > TOL_COUNT:
        raise TableError(f"{what}: rate * support = {v} is not an integer within {TOL_COUNT}")
    return int(t)


def pair_counts(p):
    """Validated integer counts (S, E, J, TP, FP) from one stored pair block."""
    S = _count(p.get("recall_support"), "recall_support")
    E = _count(p.get("precision_support"), "precision_support")
    J = _count(p.get("base_support"), "base_support")
    if S > J or E > J:
        raise TableError(f"supports exceed judged pairs: S {S}, E {E}, J {J}")
    tp_r = 0 if S == 0 else _tp_from(p.get("recall"), S, "recall")
    tp_p = 0 if E == 0 else _tp_from(p.get("precision"), E, "precision")
    if tp_r is None or tp_p is None:
        raise TableError(f"recall / precision missing with a positive support (S {S}, E {E})")
    if tp_r != tp_p:
        raise TableError(f"recall and precision imply different TP ({tp_r} vs {tp_p})")
    TP = tp_r
    if not 0 <= TP <= min(S, E):
        raise TableError(f"TP {TP} outside [0, min(S, E) = {min(S, E)}]")
    FP = E - TP
    if FP > J - S:
        raise TableError(f"FP {FP} exceeds non-share judged pairs {J - S}")
    return S, E, J, TP, FP


def pair_metrics(p):
    S, E, J, TP, FP = pair_counts(p)
    e1 = None if S == 0 else TP / S
    prec = None if E == 0 else TP / E
    u1 = None if J - S == 0 else FP / (J - S)
    lift = None if prec is None or S == 0 or J == 0 else prec / (S / J)
    return {"E1": e1, "U1": u1, "precision": prec, "lift": lift, "counts": {"S": S, "E": E, "J": J, "TP": TP, "FP": FP}}


def fmt(x, nd=4):
    if x is None:
        return "NA"
    if not _finite_number(x):
        raise TableError(f"non-finite value {x!r}")
    return f"{x:.{nd}f}"


def dfmt(x):
    return "NA" if x is None else f"{x:+.4f}"


def label(marks):
    if any(m == "NA" for m in marks):
        return "contains NA"
    if all(m == "▲" for m in marks):
        return "consistent increase"
    if all(m == "▼" for m in marks):
        return "consistent decrease"
    return "mixed"


def sign_mark(x):
    return "NA" if x is None else ("+" if x > 0 else ("−" if x < 0 else "0"))


def sign_label(signs):
    if any(s == "NA" for s in signs):
        return "contains NA"
    if all(s == "+" for s in signs):
        return "same sign + (3/3)"
    if all(s == "−" for s in signs):
        return "same sign − (3/3)"
    return "mixed"


def ci_row(r, s, key, model_val):
    b = r[f"bootstrap_vs_BASE_s{s}"][f"TC_s{s}"][key]
    mark, why = ci_mark(b)
    return {"seed": s, "TC": model_val(f"TC_s{s}"), "BASE": model_val(f"BASE_s{s}"), "n": b["n"], "diff": b.get("diff"),
            "lo": b.get("lo"), "hi": b.get("hi"), "mark": mark, "na_reason": why}


def build(score_dir, verify_dir):
    S, rows = {}, {"A": {}, "B": {}, "P": {}}
    for s in SEEDS:
        r = json.load(open(os.path.join(score_dir, f"coco_TC_vs_BASE_s{s}.json")))
        if not (r.get("population_check") or {}).get("same_rows_same_order"):
            raise TableError(f"seed {s}: population check not passed")
        S[s] = r
    for ax in A_AXES:
        rows["A"][ax] = [ci_row(S[s], s, f"A/{ax}/ap", lambda m, s=s, ax=ax: S[s]["models"][m]["A"][ax]["ap"]) for s in SEEDS]
    for sl, ax in OWN:
        k = f"{sl}/{ax}"
        rows["B"][k] = [ci_row(S[s], s, f"B/{k}/ap", lambda m, s=s, k=k: S[s]["models"][m]["B"][k]["ap"]) for s in SEEDS]
        rows["P"][k] = []
        for s in SEEDS:
            mt = pair_metrics(S[s]["models"][f"TC_s{s}"]["pairs"][k])
            mb = pair_metrics(S[s]["models"][f"BASE_s{s}"]["pairs"][k])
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
    return {"rows": rows, "verify": ver,
            "inputs": {f"s{s}": {"path": os.path.join(score_dir, f"coco_TC_vs_BASE_s{s}.json")} for s in SEEDS}}


def ci_cell(x):
    if x["mark"] == "NA":
        return f"{fmt(x['TC'])} / {fmt(x['BASE'])} / NA ({x['na_reason']})"
    return f"{fmt(x['TC'])} / {fmt(x['BASE'])} / {x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] {x['mark']} (n={x['n']})"


def write_md(res, out):
    L = ["# TCSR — TC (centred dynamic-tau caption space) vs matched v6 base, SR COCO, seeds 42 / 43 / 44", "",
         "Descriptive; not an adoption gate; earlier failed gates stand. TC − BASE. ▲ / ○ / ▼ come from the exact ends of the "
         "scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory (21 intervals). The 3-seed "
         "label is a descriptive summary, not seed-level joint significance. raw → centred is the main RECORDED args "
         "difference; the arms were also trained from different, unrecorded source snapshots (10-22 vs 10-28).", "",
         "Inputs: " + "; ".join(f"{k} {v['path']}" for k, v in res["inputs"].items()), "",
         "## A layer — whole-code AP", "", "| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for ax, rr in res["rows"]["A"].items():
        L.append(f"| {ax} | " + " | ".join(ci_cell(x) for x in rr) + f" | {label([x['mark'] for x in rr])} |")
    L += ["", "## B layer — own-slot AP", "", "| slot / axis | s42 | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for k, rr in res["rows"]["B"].items():
        L.append(f"| {k} | " + " | ".join(ci_cell(x) for x in rr) + f" | {label([x['mark'] for x in rr])} |")
    L += ["", "## Own-slot pair metrics — POINT values from validated integer counts (no interval; signs only)", "",
          "A higher U1 is not an improvement (more unrelated pairs share the code).", "",
          "| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |", "|---|---|---|---|---|---|---|"]
    for k, rr in res["rows"]["P"].items():
        for name in ("E1", "U1", "precision", "lift"):
            cells = [f"{fmt(x[name]['TC'])} / {fmt(x[name]['BASE'])} ({dfmt(x[name]['diff'])})" for x in rr]
            signs = [sign_mark(x[name]["diff"]) for x in rr]
            L.append(f"| {k} | {name} | " + " | ".join(cells) + f" | {''.join(signs)} | {sign_label(signs)} |")
        sup = [f"s{x['seed']} TC S/E/J {x['counts']['TC']['S']}/{x['counts']['TC']['E']}/{x['counts']['TC']['J']}, "
               f"BASE {x['counts']['BASE']['S']}/{x['counts']['BASE']['E']}/{x['counts']['BASE']['J']}" for x in rr]
        L.append(f"| {k} | supports | " + " | ".join(sup) + " | | |")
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
    try:
        res = build(a.score_dir, a.verify_dir)
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False, allow_nan=False)
        write_md(res, a.out)
    except (TableError, OSError, KeyError, ValueError) as e:
        print(f"[tcsr-table] refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[tcsr-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
