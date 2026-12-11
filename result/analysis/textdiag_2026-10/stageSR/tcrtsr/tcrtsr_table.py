"""TCRTSR table for ONE epoch: TC26 vs B26 (same current source) on the SR COCO population, seeds 42 / 43 / 44.
All computation is stageSR/tcsr/tcsr_table.py v2 (36860ff6, imported unchanged: build(), the CI / NA / integer-count rules, the
labels). Only the Markdown header differs (the TCSR header names a source difference that does not exist here) and the epoch is
named. Pre-registered reading (fixed before any score; descriptive, not an adoption gate):
  - e044 is the primary endpoint; e019 and e004 are fixed sensitivity epochs (no best-epoch selection, no extra epoch / arm / tuning);
  - per seed TC − BASE with the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory
    (21 intervals per epoch); 3/3 is a descriptive summary, not seed-level joint significance;
  - own-slot E1 / U1 / precision / lift are point values from validated integer counts; a higher U1 is NOT an improvement;
    shared-meaning gains (E1, precision, lift) and unshared-collision changes (U1) are read separately;
  - one recorded flag differs (cibhash_dynamic_tau_space raw -> centered), same current source; this removes the historical
    source confound but keeps the 3-seed / current-recipe / COCO-only scope; the October TC failure gate stands.
Usage: tcrtsr_table.py --epoch 44 --score_dir DIR --verify_dir DIR --out TCRTSR_TABLE_e044.md"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr")
import tcsr_table as TT  # noqa: E402  (unchanged, pinned)


def write_md(res, out, epoch):
    role = "PRIMARY endpoint" if epoch == 44 else "fixed sensitivity epoch (descriptive)"
    L = [f"# TCRTSR e{epoch:03d} — TC26 (centered dynamic-tau caption space) vs B26 (raw), same current source, SR COCO, seeds 42 / 43 / 44",
         "", f"Epoch {epoch}: {role}. Descriptive; not an adoption gate; the October TC failure gate stands. TC − BASE. ▲ / ○ / ▼ "
         "come from the exact ends of the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory "
         "(21 intervals). The 3-seed label is a descriptive summary, not seed-level joint significance. The arms were trained on "
         "2026-11-27 from the same current source and differ in one recorded flag (cibhash_dynamic_tau_space raw → centered); "
         "this is a matched current-code comparison, not a reproduction of the October runs.", "",
         "Inputs: " + "; ".join(f"{k} {v['path']}" for k, v in res["inputs"].items()), "",
         "## A layer — whole-code AP", "", "| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for ax, rr in res["rows"]["A"].items():
        L.append(f"| {ax} | " + " | ".join(TT.ci_cell(x) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## B layer — own-slot AP", "", "| slot / axis | s42 | s43 | s44 | 3-seed |", "|---|---|---|---|---|"]
    for k, rr in res["rows"]["B"].items():
        L.append(f"| {k} | " + " | ".join(TT.ci_cell(x) for x in rr) + f" | {TT.label([x['mark'] for x in rr])} |")
    L += ["", "## Own-slot pair metrics — POINT values from validated integer counts (no interval; signs only)", "",
          "A higher U1 is not an improvement (more unrelated pairs share the code). Read E1 / precision / lift (shared meaning) "
          "and U1 (unshared collisions) separately.", "",
          "| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |", "|---|---|---|---|---|---|---|"]
    for k, rr in res["rows"]["P"].items():
        for name in ("E1", "U1", "precision", "lift"):
            cells = [f"{TT.fmt(x[name]['TC'])} / {TT.fmt(x[name]['BASE'])} ({TT.dfmt(x[name]['diff'])})" for x in rr]
            signs = [TT.sign_mark(x[name]["diff"]) for x in rr]
            L.append(f"| {k} | {name} | " + " | ".join(cells) + f" | {''.join(signs)} | {TT.sign_label(signs)} |")
        sup = [f"s{x['seed']} TC S/E/J {x['counts']['TC']['S']}/{x['counts']['TC']['E']}/{x['counts']['TC']['J']}, "
               f"BASE {x['counts']['BASE']['S']}/{x['counts']['BASE']['E']}/{x['counts']['BASE']['J']}" for x in rr]
        L.append(f"| {k} | supports | " + " | ".join(sup) + " | | |")
    L += ["", "## Extraction checks", "", "| entry | gate pass | legacy (extraction) | compat | report |", "|---|---|---|---|---|"]
    for n, v in res["verify"].items():
        L.append(f"| {n} | {v['pass']} | {TT.fmt(v['values']['legacy_in_extraction'], 6)} | {TT.fmt(v['values']['sr_compat'], 6)} | "
                 f"{json.dumps(v['report'], ensure_ascii=False)[:160]} |")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, required=True, choices=(44, 19, 4))
    ap.add_argument("--score_dir", required=True)
    ap.add_argument("--verify_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcrtsr-table] {a.out} exists", file=sys.stderr)
        return 1
    try:
        res = TT.build(a.score_dir, a.verify_dir)
        res["epoch"] = a.epoch
        with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False, allow_nan=False)
        write_md(res, a.out, a.epoch)
    except (TT.TableError, OSError, KeyError, ValueError) as e:
        print(f"[tcrtsr-table] refused: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[tcrtsr-table] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
