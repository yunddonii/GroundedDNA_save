"""Apply the review_fne_launch_20261103 summary-completeness repair to stageFNE/summarize_fne.py (exact-anchor edits; run ONLY after the
fne_cells runner has exited, so no live process reads a changed file). Adds: exact final fne_stats epochs (44 / 9 / 9) with every epoch at
exactly len(opt) // 64 calls per axis (140 / 147 / 70) and finite / in-range statistics; cell rc 0 in the bundle cells.txt; fne_entry.json
mode on + bound; finite / nonnegative collision counts with valid denominators (N > 1, unrelated_pairs > 0, unrelated colliding <= colliding);
P(no shared label | collision) reported as undefined when there are 0 colliding pairs (never 0); the recorded / unrecorded fne_stats fields."""
import os, sys

P = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "summarize_fne.py")
if os.path.basename(P) == "summarize_fne.py":
    assert os.path.exists("/data/yschoi/gdna_p3exec_authority/runs/fne_cells.status"), "fne_cells has not exited yet"
s = open(P).read()
R = [
("""AXN = ("primary", "slot 2", "action", "scene")
""",
"""AXN = ("primary", "slot 2", "action", "scene")
EPOCHS = {"coco_T10W15": 44, "nus_base": 9, "flickr25k_base": 9}; STEPS = {"coco_T10W15": 140, "nus_base": 147, "flickr25k_base": 70}   # len(opt) // 64
BUNDLE = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_leo_20261103"
RECORDED = "calls, anchors, neg_total, neg_masked, masked_share, min_retained, all_masked_anchors, loss_masked_mean, loss_unmasked_mean"
UNRECORDED = "empty-element anchor counts, mean positive probability (promised in B2, not saved by fne_core; no rerun)"
"""),
("""def probs(co):
    b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2; cp = b["pair_collision"] * tot; uc = b["unrelated_colliding_pairs"]
    return {"P(coll | no shared label)": uc / max(1, b["unrelated_pairs"]), "P(no shared label | coll)": uc / cp if cp > 0 else float("nan"),
            "P(coll AND no shared label)": uc / tot}
""",
"""def fin(v):
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def coll_ok(co):
    \"\"\"finite, nonnegative counts with valid denominators (N > 1, unrelated_pairs > 0, integer unrelated colliding <= colliding).\"\"\"
    try:
        b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2
        if N <= 1 or not all(fin(b[k]) and float(b[k]) >= 0 for k in ("pair_collision", "unrelated_colliding_pairs", "unrelated_pairs")):
            return False
        cp = round(float(b["pair_collision"]) * tot); uc = float(b["unrelated_colliding_pairs"])
        return float(b["unrelated_pairs"]) > 0 and uc.is_integer() and uc <= float(b["unrelated_pairs"]) and uc <= cp
    except (KeyError, TypeError, ValueError):
        return False


def probs(co):
    b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2; cp = round(float(b["pair_collision"]) * tot); uc = float(b["unrelated_colliding_pairs"])
    return {"P(coll | no shared label)": uc / float(b["unrelated_pairs"]), "P(no shared label | coll)": (uc / cp) if cp > 0 else None,
            "P(coll AND no shared label)": uc / tot, "colliding_pairs": cp}


def pfmt(p):
    return " / ".join("undefined (0 colliding pairs)" if p[k] is None else f"{p[k]:.3e}"
                      for k in ("P(coll | no shared label)", "P(no shared label | coll)", "P(coll AND no shared label)")) + f" [{p['colliding_pairs']} colliding pairs]"


def stat_ok(v, steps):
    try:
        nums = [v[k] for k in ("calls", "anchors", "neg_total", "neg_masked", "min_retained", "all_masked_anchors", "masked_share", "loss_masked_mean", "loss_unmasked_mean")]
    except KeyError:
        return False
    if not all(fin(x) and float(x) >= 0 for x in nums):
        return False
    return (v["calls"] == steps and v["neg_masked"] <= v["neg_total"] and v["all_masked_anchors"] <= v["anchors"] and float(v["min_retained"]).is_integer()
            and 0 <= v["masked_share"] <= 1)


def cell_rc0(tag):
    p = os.path.join(BUNDLE, "cells.txt")
    if not os.path.exists(p):
        return False
    rcs = [ln.split("|", 2)[0] for ln in open(p) if ln.split("|", 2)[1:2] == [tag]]
    return bool(rcs) and rcs[-1] == "0"
"""),
("""    if cc is None or dc is None or "unrelated_colliding_pairs" not in (cc or {}).get("BIOG", {}) or "unrelated_colliding_pairs" not in (dc or {}).get("BIOG", {}):
        out["missing"].append("collision decomposition (unrelated pairs)")
    if st is None or not st.get("per_epoch"):
        out["missing"].append("fne_stats.json")
    else:
        last = st["per_epoch"][max(st["per_epoch"], key=lambda e: int(e))]
        if sorted(last) != ["1", "2", "3", "4"] or not all(v["calls"] > 0 and np.isfinite(v["masked_share"]) for v in last.values()):
            out["missing"].append("fne_stats last epoch: 4 axes with calls and finite masked share")
        out["fne_last"] = last
""",
"""    if cc is None or dc is None or not coll_ok(cc) or not coll_ok(dc):
        out["missing"].append("collision decomposition: finite nonnegative counts / valid denominators")
    if st is None or not st.get("per_epoch"):
        out["missing"].append("fne_stats.json")
    else:
        pe = st["per_epoch"]; ks = sorted(pe, key=int); E = EPOCHS[g]
        if ks != [str(e) for e in range(E + 1)]:
            out["missing"].append(f"fne_stats epochs {ks[0]}..{ks[-1]} ({len(ks)}) != 0..{E}")
        else:
            bad = [f"e{e} axes {sorted(pe[e])}" for e in ks if sorted(pe[e]) != ["1", "2", "3", "4"]]
            bad += [f"e{e} axis {m}" for e in ks for m, v in pe[e].items() if not stat_ok(v, STEPS[g])]
            if bad:
                out["missing"].append("fne_stats invalid (calls != %d or non-finite / out-of-range): " % STEPS[g] + ", ".join(bad[:6]))
        out["fne_last"] = pe[ks[-1]]
    en = jl(os.path.join(rd, "fne_entry.json")) if rd else None
    if not (en and en.get("mode") == "on" and en.get("bound") is True):
        out["missing"].append("fne_entry.json (mode on, bound)")
    if not cell_rc0(TAG[g]):
        out["missing"].append("cell exit rc 0 in the bundle cells.txt")
"""),
("""              "| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | "
              + " / ".join(f"{v:.3e}" for v in r["prob_c"].values()) + " -> " + " / ".join(f"{v:.3e}" for v in r["prob_d"].values()) + " |",
""",
"""              "| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | "
              + pfmt(r["prob_c"]) + " -> " + pfmt(r["prob_d"]) + " |",
"""),
("""              + "; ".join(f"{AXN[int(m) - 1]} {v['loss_masked_mean']:.3f} vs {v['loss_unmasked_mean']:.3f}" for m, v in sorted(fl.items())) + " |", "",
""",
"""              + "; ".join(f"{AXN[int(m) - 1]} {v['loss_masked_mean']:.3f} vs {v['loss_unmasked_mean']:.3f}" for m, v in sorted(fl.items())) + " |",
              f"| fne_stats fields | recorded: {RECORDED}; NOT recorded: {UNRECORDED}; epochs 0..{EPOCHS[g]} at {STEPS[g]} calls per axis checked; cell rc 0 |", "",
"""),
]
for a, b in R:
    assert s.count(a) == 1, ("anchor", a[:70], s.count(a))
    s = s.replace(a, b)
open(P, "w").write(s)
print("repaired", P)
