"""FNE-LEO summary (2026-11-03; decision_fne_leo_screen_20261103, owner protocol 21:36 B4). CURRENT = the existing seed-42 parent outputs
(summarize_rcd.read; the paired control, no new control run); FNELEO = the from-scratch seed-42 run scored by the existing chain (default path).
Same validation queries -> full opt_train DB, final global-first BIOG. Per dataset, full unrounded finite paired values govern:
  guard: mAP delta >= -.008; U/N delta >= -.05; S4 delta >= 0; own-lift rel >= -.05 every axis; decoding AP delta >= -.005 every axis;
         near P(share | d = 1) rel >= -.05 every axis; validity 1.0 / 15.
  collision-improvement claim only if U/N up AND pair down; tuple / RAW / BIOG U/N; unrelated collisions with three DISTINCT probabilities:
  P(collision | no shared label), P(no shared label | collision), P(collision AND no shared label) (labels = evaluation only).
  realized exclusion: last-epoch masked share of negatives per axis, min retained negatives per anchor, all-masked anchors (fne_stats.json).
A guard pass = screen eligibility / preservation, not efficacy or adoption; effect sizes and remaining losses are reported with it. Any
missing / non-finite input -> INCOMPLETE (never PASS). Exit 0 = complete, 1 = incomplete."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TDIR = os.path.dirname(HERE); RA = os.path.join(TDIR, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; ARM = "FNELEO"
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); RES = "/home/yschoi/GroundedDNA/result"
TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15FNELEO_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSFNELEO_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSFNELEO_N9_s42"}
AXN = ("primary", "slot 2", "action", "scene")
EPOCHS = {"coco_T10W15": 44, "nus_base": 9, "flickr25k_base": 9}; STEPS = {"coco_T10W15": 140, "nus_base": 147, "flickr25k_base": 70}   # len(opt) // 64
BUNDLE = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_leo_20261103"
RECORDED = "calls, anchors, neg_total, neg_masked, masked_share, min_retained, all_masked_anchors, loss_masked_mean, loss_unmasked_mean"
UNRECORDED = "empty-element anchor counts, mean positive probability (promised in B2, not saved by fne_core; no rerun)"


def read(g, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out", which)
    try:
        return SR.read(g, 42, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def coll(g, which):
    p = os.path.join(RA, "collision", f"{g}_s42.json") if which == "CURRENT" else os.path.join(HERE, "out", which, "collision", f"{g}_s42.json")
    return jl(p)


def fin(v):
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def coll_ok(co):
    """finite, nonnegative counts with valid denominators (N > 1, unrelated_pairs > 0, integer unrelated colliding <= colliding)."""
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


def run_dir(g):
    m = glob.glob(os.path.join(RES, f"*_{TAG[g]}+bs+64+e+60+proj_lr+0.001"))
    return m[0] if len(m) == 1 else None


def cell(g):
    c, d = read(g, "CURRENT"), read(g, ARM); cc, dc = coll(g, "CURRENT"), coll(g, ARM); rd = run_dir(g)
    st = jl(os.path.join(rd, "fne_stats.json")) if rd else None
    out = {"c": c, "d": d, "run_dir": rd, "missing": []}
    for w, x in (("CURRENT", c), (ARM, d)):
        if x is None:
            out["missing"].append(f"{w} scorer outputs"); continue
        req = ("mAP", "UB", "UK", "UR", "pair", "S4") + (("valid", "L") if w == ARM else ())   # CURRENT validity is not in its collision file
        out["missing"] += [f"{w} {k}" for k in req if not SR.finite(x.get(k))]
        out["missing"] += [f"{w} {k} (4 finite)" for k in ("own", "dec", "p1") if not (SR.finite(x.get(k)) and len(x[k]) == 4)]
    if c is not None and SR.finite(c.get("own")) and not all(v > 0 for v in c["own"]):
        out["missing"].append("CURRENT own <= 0")
    if c is not None and SR.finite(c.get("p1")) and not all(v > 0 for v in c["p1"]):
        out["missing"].append("CURRENT P(share|d=1) <= 0")
    if cc is None or dc is None or not coll_ok(cc) or not coll_ok(dc):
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
    if out["missing"]:
        return out
    own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(); dec_d = (np.array(d["dec"]) - np.array(c["dec"])).tolist()
    p1_rel = (np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist()
    crit = {"mAP delta >= -.008": d["mAP"] - c["mAP"] >= -0.008, "U/N delta >= -.05": d["UB"] - c["UB"] >= -0.05, "S4 delta >= 0": d["S4"] - c["S4"] >= 0,
            "own-lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel), "decoding AP delta >= -.005 every axis": all(x >= -0.005 for x in dec_d),
            "near rel >= -.05 every axis": all(x >= -0.05 for x in p1_rel), "validity 1.0 / 15": d["valid"] == 1.0 and d["L"] == 15}
    imp = bool(d["UB"] > c["UB"] and d["pair"] < c["pair"])
    out.update(own_rel=own_rel, dec_d=dec_d, p1_rel=p1_rel, criteria=crit, gate=all(crit.values()), collision_metrics_improved=imp,
               prob_c=probs(cc), prob_d=probs(dc), coll_c=cc["BIOG"], coll_d=dc["BIOG"])
    return out


def main():
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    L = ["# FNE-LEO — local lexical-element-overlap negative exclusion vs the working parent (seed 42 screen)", "",
         "CURRENT + one change: in the per-slot pre-VQ instance NT-Xent of the LOCAL slots, in-batch negatives whose axis caption shares a filtered",
         "lexical element (A3 v6 rules, fitted on all own opt-train rows, max_df .20) are removed from the denominator (both views, symmetric).",
         "Positive, global slot, dynamic tau, normalization and every other component unchanged; no attraction term. Action = action-caption",
         "content-word overlap (can be a shared object noun), not verified same action. Readings: validation queries -> full opt_train DB, final",
         "BIOG, existing scorers (default path); paired with the existing CURRENT seed-42 outputs. Guard pass = screen eligibility, not adoption.", ""]
    out, verd, complete = {}, [], True
    for g in GROUPS:
        L += [f"## {g}", ""]; r = cell(g); out[g] = r
        if r["missing"]:
            L += [f"INCOMPLETE — {'; '.join(r['missing'])}", ""]; complete = False; verd.append(None); continue
        c, d, cc, dc = r["c"], r["d"], r["coll_c"], r["coll_d"]; fl = r["fne_last"]
        L += ["| reading | CURRENT -> FNE-LEO |", "|---|---|",
              f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
              f"| U/N tuple / RAW / BIOG | {c['UK']:.4f} / {c['UR']:.4f} / {c['UB']:.4f} -> {d['UK']:.4f} / {d['UR']:.4f} / {d['UB']:.4f} (BIOG Δ {d['UB'] - c['UB']:+.4f}) |",
              f"| pair collision (BIOG) | {c['pair']:.3e} -> {d['pair']:.3e} |",
              f"| singleton fraction / largest bucket | {cc['singleton_fraction']:.3f} / {cc['largest_bucket']} -> {dc['singleton_fraction']:.3f} / {dc['largest_bucket']} |",
              "| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | "
              + pfmt(r["prob_c"]) + " -> " + pfmt(r["prob_d"]) + " |",
              f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
              f"| own lift per axis ({' / '.join(AXN)}) | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(r['own_rel'])}) |",
              f"| codon-only decoding AP per axis | {f3(c['dec'])} -> {f3(d['dec'])} (Δ {f4(r['dec_d'])}) |",
              f"| near P(share given d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} (rel {pc(r['p1_rel'])}) |",
              f"| validity / length | {d['valid']} / {d['L']} |",
              "| last-epoch exclusion: masked share of negatives / min retained per anchor / all-masked anchors | "
              + "; ".join(f"{AXN[int(m) - 1]} {v['masked_share']:.3f} / {v['min_retained']} / {v['all_masked_anchors']}" for m, v in sorted(fl.items())) + " |",
              "| last-epoch local loss masked vs unmasked (same batches; descriptive, not a benefit) | "
              + "; ".join(f"{AXN[int(m) - 1]} {v['loss_masked_mean']:.3f} vs {v['loss_unmasked_mean']:.3f}" for m, v in sorted(fl.items())) + " |",
              f"| fne_stats fields | recorded: {RECORDED}; NOT recorded: {UNRECORDED}; epochs 0..{EPOCHS[g]} at {STEPS[g]} calls per axis checked; cell rc 0 |", "",
              "guard: " + "; ".join(f"{k} {'✓' if v_ else '✗'}" for k, v_ in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}; "
              f"collision metrics improved (U/N up AND pair down): {'yes' if r['collision_metrics_improved'] else 'no'}", ""]
        verd.append(r["gate"])
    L.append("Seed-42 screen: " + ("INCOMPLETE" if not complete or any(v is None for v in verd) else ("all guards PASS on 3 / 3 datasets (screen eligibility only; not adoption)" if all(verd) else f"FAIL ({sum(map(bool, verd))} / 3 datasets pass) -> not a common-model candidate")))
    L += ["", "Limits: lexical proxy (not semantic equivalence; does not certify that both crops keep the element); the semantic endpoints use the",
          "same vocabulary (opt-train fitting, held-out evaluation: generalization within the lexical target, not independent visual truth or",
          "unseen-combination generalization); selection vs fewer negatives is not isolated (no random control); the text-DNA term's false",
          "negatives and augmentation mismatch are untouched; one seed, no significance. Lower masked training loss is not a benefit."]
    open(os.path.join(HERE, "SUMMARY_FNE_s42.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_fne_s42.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
