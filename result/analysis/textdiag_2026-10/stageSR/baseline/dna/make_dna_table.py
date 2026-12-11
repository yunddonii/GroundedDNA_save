"""Read SRB_DNA_s42.json (controls must pass) and write SRB_DNA_s42_TABLE.md. Read-only tabulation; no score is recomputed.
v2 (2026-11-29, supervision groundeddna-ec post-run review R1-R5): states the two AP definitions, individual ranks, the scope of
"same DNA", the exact control scope and the inherited limits. v1 preserved as make_dna_table_v1_ada5bd70.py.txt."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.join(HERE, "out_20261129", "SRB_DNA_s42.json")
OUT = os.path.join(HERE, "out_20261129", "SRB_DNA_s42_TABLE.md")
AX = ("O", "O-p", "A", "L")
OURS = ("CURRENT_s42", "CPD_s42", "TC_s42_e044")
ORDER = ["crovca_estar", "sdc_paper_estar", "oh_estar", "cibhash_estar", "bihalf_estar", "cimon_estar", "mls3rduh_estar",
         "greedyhash_estar", "hhch_estar", "oh_final", "cibhash_final", "sdc_paper_final", "bihalf_final", "cimon_final",
         "hhch_final"]

HEADER = """# SRB-DNA COCO s42: baselines rescored in DNA space (validation 1000 queries / opt_train 9000 gallery)

**Status.** Exploratory point values: COCO, seed 42, one population, no new confidence intervals. Baseline rows inherit the SRB
scope: substitute CLIP features, and E* checkpoints selected by D6 raw-15-base Hamming mAP@R on these same 1,000 validation
queries (CURRENT was also exposed to this validation set; the two selection biases are not assumed to cancel). 15 baseline rows
are checkpoints of 9 methods (E* + last-saved), not 15 independent methods. packbio is a post-hoc transform of those
checkpoints, not an independently selected packbio baseline. Whole-code retrieval (A layer, label mAP@R) does not establish
slot-level semantic separation or own-slot sharing; the TCX screen failure and scientific_goal_met=false are unchanged.

**Codes and distance.** Ours: stored final BIOG 15-nt DNA (global-first tie-break among minimum-edit projections), nucleotide
Hamming. Baselines, from the stored native bits (z >= 0 -> 1): `bits` native 30-bit bit Hamming (the 11-26 SRB table);
`pack` consecutive bit pairs -> 15 bases (2*b0 + b1), nucleotide Hamming (paper Phase-4 rule; two flipped bits inside one pair
count once, so the geometry differs from bit Hamming); `packbio` pack + dp_base_hamming_v1 projection (GC .40-.60 = 6..9 of
15 nt, max homopolymer run 3), nucleotide Hamming. "Same DNA" here means the same length, alphabet, distance and GC/run
constraints; the projection tie rule differs (ordinary dp_base_hamming_v1 for baselines vs BIOG global-first for ours), so it is
a constraint-matched nucleotide comparison, not an identical projection policy. Baselines have no semantic global slot; no
global-first role was assigned to their first 3 nt and no re-projection was run.

**Two different AP metrics (not the same metric with two tie rules).**
- `legacy` mAP@R = evaluation_siglip2._ap_at_r on a stable ascending sort in gallery order (ties broken by gallery order):
  the sum of precision at each relevant hit inside the top R, divided by the number of relevant items FOUND inside the top R;
  a query with no relevant item in the top R scores 0. This is the headline mAP@R rule and reproduces the stored mid-eval values.
- `tie-aware` mAP@R = the expected numerator over all orderings inside each distance tie, divided by min(total judged relevant
  items, R); a query with no relevant item is excluded (not scored 0).
- The two differ in tie treatment AND in denominator and zero-query handling, so differences in level or rank between the two
  columns cannot be attributed to ties alone. Each is reported as its own metric. Relevance = multi-hot label Jaccard > 0; R 5000.

**Controls (runtime gate of srb_dna_rescore.py).** bits-mode A-layer AP equal (exact scalar) to SRB_s42.json for 15 baselines x
4 axes (O, O-p, A, L) and for CURRENT x 4 axes; legacy mAP@R of CURRENT / CPD / TC s42 within 1e-9 of the stored records; pack
differs from bits for at least one baseline; packbio output 100 % valid. Post hoc, the supervision found CURRENT + 15 x 6 axes =
96 AP cells equal in the aggregate JSONs. These are aggregate reproductions, not a bitwise check of the code arrays. The new tool
did not re-run the cross-model population/order gate (check_same_population) or the gallery-label alignment; the same-population
evidence is inherited: all 18 input files hash-match their audited SRB / SR / TCX sidecars (baselines share template f44f7eb0 and
the image-ID metadata; 1000 / 9000 on every sidecar).
"""


def f(x):
    return "NA" if x is None else f"{x:.4f}"


def ranks(m, key):
    rows = [(n, m[n]["label"][key]) for n in OURS] + [(n, m[n]["packbio"]["label"][key]) for n in ORDER if n in m]
    rows.sort(key=lambda t: -t[1])
    return rows


def main():
    j = json.load(open(J))
    if not j.get("pass") or j.get("controls_problems"):
        print("controls failed; no table", file=sys.stderr)
        return 3
    m = j["models"]
    nq = {a: m["CURRENT_s42"]["A"][a].get("ap_n") for a in AX}
    L = [HEADER, f"Effective queries per axis AP (O / O-p / A / L): {nq['O']} / {nq['O-p']} / {nq['A']} / {nq['L']}; A and L are "
         "caption-word proxy judgements on the judged subsets.", "",
         "## 1. Whole-code label retrieval mAP@R (R 5000)", "",
         "| model | code | legacy mAP@R | tie-aware mAP@R | gallery unique |", "|---|---|---|---|---|"]
    for n in OURS:
        r = m[n]
        L.append(f"| {n} | final BIOG DNA 15 nt | {f(r['label']['legacy_mAP_at_R'])} | {f(r['label']['tie_mAP_at_R'])} | "
                 f"{r['gallery_unique_code_ratio']:.3f} |")
    for n in ORDER:
        if n not in m:
            continue
        for mode, lab in (("bits", "30 bit, bit Hamming"), ("pack", "15 nt pair-packed"), ("packbio", "15 nt packed + bio projection")):
            r = m[n][mode]
            L.append(f"| {n} | {lab} | {f(r['label']['legacy_mAP_at_R'])} | {f(r['label']['tie_mAP_at_R'])} | "
                     f"{r['gallery_unique_code_ratio']:.3f} |")
    L += ["", "**Individual ranks, row set = 15 packbio baseline checkpoint rows + our 3 BIOG rows (each metric separately).**", ""]
    for key, lab in (("legacy_mAP_at_R", "legacy"), ("tie_mAP_at_R", "tie-aware")):
        L.append(f"- {lab}: " + ", ".join(f"{i + 1} {n} {v:.4f}" for i, (n, v) in enumerate(ranks(m, key)[:8])) + ", ...")
    L += ["", "## 2. A layer AP@R (R 5000, tie-aware) per axis", "",
          "| model | code | O | O-p | A | L |", "|---|---|---|---|---|---|"]
    for n in OURS:
        L.append(f"| {n} | BIOG | " + " | ".join(f(m[n]["A"][a]["ap"]) for a in AX) + " |")
    for n in ORDER:
        if n not in m:
            continue
        for mode in ("bits", "pack", "packbio"):
            L.append(f"| {n} | {mode} | " + " | ".join(f(m[n][mode]["A"][a]["ap"]) for a in AX) + " |")
    L += ["", "**Named gaps (packbio rows; point values, no intervals).**", ""]
    for ours in ("CURRENT_s42", "CPD_s42"):
        for a in ("O-p", "L"):
            L.append(f"- {ours} {a}: " + ", ".join(
                f"− {b} {m[ours]['A'][a]['ap'] - m[b]['packbio']['A'][a]['ap']:+.4f}"
                for b in ("crovca_estar", "oh_estar", "sdc_paper_estar", "cibhash_estar")))
    L += ["", "## 3. Bio projection of the baseline codes", "", "| model | valid before (q / g) | mean edits (q / g) |", "|---|---|---|"]
    for n in ORDER:
        if n in m:
            p = m[n]["projection"]
            L.append(f"| {n} | {p['q_valid_before']:.3f} / {p['g_valid_before']:.3f} | {p['q_mean_edits']:.3f} / {p['g_mean_edits']:.3f} |")
    L += ["", "Post-hoc reproducibility appendix (current source hashes, projection settings, gaps): `REPRO_APPENDIX_posthoc_20261129.md`."]
    open(OUT, "w").write("\n".join(L) + "\n")
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
