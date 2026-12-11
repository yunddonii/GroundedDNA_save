"""Read the NF score JSONs (gates must pass) and write NF_DNA_TABLE.md. Read-only tabulation; no score is recomputed.
Usage: nf_table.py --score_dir DIR --out OUT.md"""
import argparse
import json
import os
import sys

DS = (("nus", "NUS-WIDE"), ("flickr", "Flickr25k (axes provisional: report only)"))
OURS = ("CURRENT_{ds}_s42", "CPD_{ds}_s42", "TC_{ds}_s42_e009")

HEADER = """# SRB-DNA NF: NUS-WIDE and Flickr25k baselines in DNA space (seed 42; validation queries / opt_train gallery)

**Status.** Exploratory point values: seed 42, one population per dataset, no confidence intervals. Baseline rows are
checkpoints (E* + last-saved) of 9 methods, run on substitute CLIP features (the SR cache's global features; the original
/data training caches are unreadable); E* was selected by the D6 raw-15-base Hamming mAP@R on the same carved validation
queries, and our models also saw this validation set (selection biases not assumed to cancel). packbio is a post-hoc transform
of those checkpoints. Whole-code retrieval does not establish slot-level semantic separation; the TCX failure and
scientific_goal_met=false are unchanged. Flickr axes are provisional (no column-name source) and are reported, not judged.

**Codes and distance.** Baselines are compared as 4-base DNA with nucleotide Hamming: `pack` (consecutive bit pairs, 2*b0 + b1)
and `packbio` (pack + dp_base_hamming_v1 projection, GC .40-.60 = 6..9 of 15 nt, max run 3). `bits` (native 30-bit bit
Hamming) is a labelled control column only. Ours: stored final BIOG DNA (global-first tie-break). Constraint-matched, not an
identical projection policy.

**Two different AP metrics.** legacy = stable gallery-order sort; sum of precision at relevant hits inside the top R divided by
the number of relevant items FOUND inside the top R (0 when none) -- the headline mAP@R rule. tie-aware = expected numerator over
tie orderings divided by min(total judged relevant items, R); queries without relevant items excluded. They differ in tie
treatment AND denominator, so level or rank differences between the two are not attributable to ties alone. R 5000;
relevance = multi-hot Jaccard > 0.

**Bases and population.** CURRENT and CPD are separate bases: their rows are listed and ranked individually and are never
pooled or averaged; TC (CPD + centered tau, e009) is shown as given. Fixed population only: carved validation queries vs the
opt_train gallery of the train split; the official test split is never used for selection, control or gate.

**Gates (all passed for every table below).** G1 our legacy mAP@R = stored record; G2 every input sha256 = expected; G3
cross-input population/order check; G4 query + gallery labels = annotation, every input; G5 packbio 100 % valid; G6 pack != bits
for >= 1 baseline; G7 every legacy mAP@R = an independent implementation (evaluation_siglip2 for DNA codes, base_model for
bits); G8 population size; G9 scored baseline rows = exactly the manifest's listed rows (same-as-E* and NA rows are not
scored). Fail-closed COCO control, run first: the NF extractor reproduced the audited extract14 CIBHash E* and final arrays
bitwise, and the NF scorer reproduced every SRB_DNA_s42.json value of CURRENT / CPD / TC and both CIBHash rows (bits, pack,
packbio) and the SRB_s42.json bits A-layer AP exactly.
"""


def f(x):
    return "NA" if x is None else f"{x:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--score_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cj = json.load(open(os.path.join(a.score_dir, "NF_CONTROL_coco.json")))
    if not cj.get("pass") or cj.get("controls_problems") or not cj.get("control"):
        print("COCO control did not pass; no table", file=sys.stderr)
        return 4
    L = [HEADER, f"COCO control record: NF_CONTROL_coco.json pass = {cj['pass']} ({len(cj['models'])} rows re-scored).", ""]
    for ds, title in DS:
        j = json.load(open(os.path.join(a.score_dir, f"NF_DNA_{ds}_s42.json")))
        if not j.get("pass") or j.get("controls_problems"):
            print(f"{ds}: gates failed; no table", file=sys.stderr)
            return 3
        m = j["models"]
        ours = [o.format(ds=ds) for o in OURS]
        base = sorted(n for n in m if n not in ours)
        axes = [k for k in m[ours[0]]["A"]]
        nq = {k: m[ours[0]]["A"][k].get("ap_n") for k in axes}
        L += [f"## {title}", "", "Effective queries per axis AP: " + ", ".join(f"{k} {nq[k]}" for k in axes), "",
              "### Whole-code label mAP@R (R 5000)", "", "| model | code | legacy | tie-aware | gallery unique |",
              "|---|---|---|---|---|"]
        for n in ours:
            r = m[n]
            L.append(f"| {n} | final BIOG DNA | {f(r['label']['legacy_mAP_at_R'])} | {f(r['label']['tie_mAP_at_R'])} | "
                     f"{r['gallery_unique_code_ratio']:.3f} |")
        for n in base:
            for mode in ("packbio", "pack", "bits"):
                r = m[n][mode]
                lab = {"packbio": "15 nt packed + bio", "pack": "15 nt pair-packed", "bits": "30 bit (control)"}[mode]
                L.append(f"| {n} | {lab} | {f(r['label']['legacy_mAP_at_R'])} | {f(r['label']['tie_mAP_at_R'])} | "
                         f"{r['gallery_unique_code_ratio']:.3f} |")
        L += ["", "**Individual ranks** (row set = packbio baseline rows + our 3 BIOG rows):", ""]
        for key, lab in (("legacy_mAP_at_R", "legacy"), ("tie_mAP_at_R", "tie-aware")):
            L.append(f"- {lab}: " + ", ".join(f"{r['rank']} {r['row']} {r['value']:.4f}" for r in j["ranks"][key][:8]) + ", ...")
        L += ["", "### A layer AP@R per axis (tie-aware, R 5000)", "", "| model | code | " + " | ".join(axes) + " |",
              "|---|---|" + "---|" * len(axes)]
        for n in ours:
            L.append(f"| {n} | BIOG | " + " | ".join(f(m[n]["A"][k]["ap"]) for k in axes) + " |")
        for n in base:
            for mode in ("packbio", "pack", "bits"):
                L.append(f"| {n} | {mode} | " + " | ".join(f(m[n][mode]["A"][k]["ap"]) for k in axes) + " |")
        L += ["", "### Bio projection of the baseline codes", "", "| model | valid before (q / g) | mean edits (q / g) |",
              "|---|---|---|"]
        for n in base:
            p = m[n]["projection"]
            L.append(f"| {n} | {p['q_valid_before']:.3f} / {p['g_valid_before']:.3f} | {p['q_mean_edits']:.3f} / {p['g_mean_edits']:.3f} |")
        L.append("")
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing", file=sys.stderr)
        return 2
    open(a.out, "w").write("\n".join(L) + "\n")
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
