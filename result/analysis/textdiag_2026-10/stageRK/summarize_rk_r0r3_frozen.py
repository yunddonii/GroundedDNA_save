"""Router screen summary (2026-11-02; router_cbm_review_20261102.txt). R0 = the existing CURRENT outputs (summarize_rcd.read); R1-R3 = the same
scorers through rk_score.py. No training and no fitted component, so every reading is on the standard validation protocol (DB = opt_train).
Comparisons: R0-R1 (post-plan top-p), R1-R2 (K = 4 aggregation at no mask), R2-R3 (K = 4 vs 8). Descriptive; seed 42 only; no gate."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(HERE), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); MODES = ("R0", "R1", "R2", "R3")


def read(g, m):
    SR.O = RCD_O if m == "R0" else os.path.join(HERE, "out", m)
    try:
        return SR.read(g, 42, "CURRENT" if m == "R0" else m)
    finally:
        SR.O = RCD_O


def rk_stats(g, m):
    p = os.path.join(HERE, "out", m, "mideval", f"{g}_s42.log")
    if m == "R0" or not os.path.exists(p):
        return None
    ln = [l for l in open(p) if l.startswith("[rk] ")]
    return json.loads(ln[-1][5:]) if ln else None


def probe(m):
    p = os.path.join(HERE, "out", m, "probe", "coco_T10W15_s42.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))["modes"]["D"]; pm = lambda k: [x["mean"] for x in d[k]["per_slot"]]
    return {"primary": pm("mass_ratio_primary"), "other": pm("mass_ratio_other"), "fg": pm("mass_ratio_fg"), "k_mean": d["k_mean"]["mean"],
            "k1_frac": d["k1_frac"]["mean"], "HI_pairs_mean": d["HI_pairs_mean"]["mean"] if isinstance(d["HI_pairs_mean"], dict) else d["HI_pairs_mean"],
            "slot_token_cos": d["slot_token_cos"]["mean"]}


def main():
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v)
    L = ["# Router screen R0-R3 — no training, seed 42 (deployment plan replaced; values, anchors, epsilon, lambdas, codebooks, heads, BIOG, IDs fixed)", "",
         "R0 current (UOT + confidence-adaptive top-p); R1 the same UOT plan, no post-plan mask; R2 per-image spherical k-means K = 4 on the routing keys ->",
         "the same UOT with membership-count mass, lifted to patches, no mask; R3 K = 8. Validation protocol (queries -> DB = opt_train; nothing was",
         "fitted). Global-first BIOG. Axes primary / slot 2 / action / scene. The screen shifts the VQ input distribution of a model trained on R0; a",
         "drop is not a verdict on a retrained reader. Descriptive, one seed, no test.", ""]
    out = {}
    for g in GROUPS:
        R = {m: read(g, m) for m in MODES}; out[g] = {"readings": R, "rk": {m: rk_stats(g, m) for m in MODES}}
        L += [f"## {g}", "", "| reading | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
        if any(R[m] is None for m in MODES):
            L += [f"| INCOMPLETE | " + " | ".join("ok" if R[m] else "missing" for m in MODES) + " |", ""]; continue
        row = lambda name, fn: L.append(f"| {name} | " + " | ".join(fn(R[m], m) for m in MODES) + " |")
        row("val mAP@R (BIOG)", lambda r, m: f"{r['mAP']:.4f}" + ("" if m == "R0" else f" ({r['mAP'] - R['R0']['mAP']:+.4f})"))
        row("U/N (BIOG)", lambda r, m: f"{r['UB']:.3f}" + ("" if m == "R0" else f" ({r['UB'] - R['R0']['UB']:+.3f})"))
        row("pair collision (BIOG)", lambda r, m: f"{r['pair']:.2e}")
        row("tuple U_K/N", lambda r, m: f"{r['UK']:.3f}")
        row("S4", lambda r, m: f"{r['S4']:.3f}" + ("" if m == "R0" else f" ({r['S4'] - R['R0']['S4']:+.3f})"))
        row("own lift per axis", lambda r, m: f3(r["own"]))
        row("own lift rel. to R0", lambda r, m: "—" if m == "R0" else " / ".join(f"{a / b - 1:+.0%}" for a, b in zip(r["own"], R["R0"]["own"])))
        row("codon-only decoding AP per axis", lambda r, m: f3(r["dec"]))
        row("P(share | d = 1) per axis", lambda r, m: f3(r["p1"]) if r["p1"] else "n/a")
        row("validity / length", lambda r, m: f"{r['valid']} / {r['L']}" if r.get("valid") is not None else "n/r")
        rk = out[g]["rk"]
        row("plan argmax == R0 (patch level)", lambda r, m: "1" if m == "R0" else (f"{rk[m]['argmax_agree_vs_R0_postmask']:.3f}" if rk[m] else "n/a"))
        row("slot mass fraction", lambda r, m: "—" if m == "R0" else (f3(rk[m]["slot_mass_fraction"]) if rk[m] else "n/a"))
        row("largest cluster (patches of 196) / min cluster / empty events", lambda r, m: (f"{rk[m]['largest_cluster_mean']:.1f} / {rk[m]['cluster_size_min']} / {rk[m]['empty_cluster_events']}" if rk[m] and m in ("R2", "R3") else "—"))
        row("internal UOT control max |diff| vs premask", lambda r, m: "—" if m == "R0" else (f"{rk[m]['ctrl_maxdiff_vs_premask']:.1e}" if rk[m] else "n/a"))
        L.append("")
    P = {m: probe(m) for m in MODES}; out["probe"] = P
    L += ["## COCO grounding (router_probe, deployment mode D, 1,000 held-out rows, GT maps; mass ratio, chance 1)", "",
          "| reading | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
    if all(P[m] for m in MODES):
        for k, nm in (("primary", "primary-object map, per slot"), ("other", "other-object map, per slot"), ("fg", "foreground map, per slot")):
            L.append(f"| {nm} | " + " | ".join(f3(P[m][k]) for m in MODES) + " |")
        for k, nm in (("k_mean", "slots reached per patch (k mean)"), ("k1_frac", "patches reaching one slot"), ("HI_pairs_mean", "slot overlap (histogram intersection)"),
                      ("slot_token_cos", "slot token cosine")):
            L.append(f"| {nm} | " + " | ".join(f"{P[m][k]:.3f}" for m in MODES) + " |")
    else:
        L.append("| INCOMPLETE | " + " | ".join("ok" if P[m] else "missing" for m in MODES) + " |")
    L += ["", "Nothing trained; no test, terminal or pin access."]
    open(os.path.join(HERE, "SUMMARY_RK_s42.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_rk_s42.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if all(all(v is not None for v in out[g]["readings"].values()) for g in GROUPS) and all(P.values()) else 1)


if __name__ == "__main__":
    main()
