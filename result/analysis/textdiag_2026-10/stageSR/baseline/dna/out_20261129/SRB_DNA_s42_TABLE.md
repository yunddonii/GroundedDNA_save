# SRB-DNA COCO s42: baselines rescored in DNA space (validation 1000 queries / opt_train 9000 gallery)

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

Effective queries per axis AP (O / O-p / A / L): 1000 / 999 / 513 / 458; A and L are caption-word proxy judgements on the judged subsets.

## 1. Whole-code label retrieval mAP@R (R 5000)

| model | code | legacy mAP@R | tie-aware mAP@R | gallery unique |
|---|---|---|---|---|
| CURRENT_s42 | final BIOG DNA 15 nt | 0.6260 | 0.4692 | 0.464 |
| CPD_s42 | final BIOG DNA 15 nt | 0.6171 | 0.4621 | 0.422 |
| TC_s42_e044 | final BIOG DNA 15 nt | 0.6126 | 0.4552 | 0.415 |
| crovca_estar | 30 bit, bit Hamming | 0.6581 | 0.5008 | 0.530 |
| crovca_estar | 15 nt pair-packed | 0.6444 | 0.4751 | 0.530 |
| crovca_estar | 15 nt packed + bio projection | 0.6320 | 0.4611 | 0.518 |
| sdc_paper_estar | 30 bit, bit Hamming | 0.6317 | 0.4606 | 0.690 |
| sdc_paper_estar | 15 nt pair-packed | 0.6112 | 0.4394 | 0.690 |
| sdc_paper_estar | 15 nt packed + bio projection | 0.5947 | 0.4241 | 0.678 |
| oh_estar | 30 bit, bit Hamming | 0.6237 | 0.4698 | 0.465 |
| oh_estar | 15 nt pair-packed | 0.6212 | 0.4634 | 0.465 |
| oh_estar | 15 nt packed + bio projection | 0.6088 | 0.4492 | 0.447 |
| cibhash_estar | 30 bit, bit Hamming | 0.6257 | 0.4630 | 0.709 |
| cibhash_estar | 15 nt pair-packed | 0.6006 | 0.4353 | 0.709 |
| cibhash_estar | 15 nt packed + bio projection | 0.5860 | 0.4222 | 0.689 |
| bihalf_estar | 30 bit, bit Hamming | 0.5873 | 0.4520 | 0.319 |
| bihalf_estar | 15 nt pair-packed | 0.5828 | 0.4446 | 0.319 |
| bihalf_estar | 15 nt packed + bio projection | 0.5774 | 0.4367 | 0.307 |
| cimon_estar | 30 bit, bit Hamming | 0.5743 | 0.4323 | 0.553 |
| cimon_estar | 15 nt pair-packed | 0.5668 | 0.4153 | 0.553 |
| cimon_estar | 15 nt packed + bio projection | 0.5536 | 0.3994 | 0.531 |
| mls3rduh_estar | 30 bit, bit Hamming | 0.5275 | 0.3621 | 0.618 |
| mls3rduh_estar | 15 nt pair-packed | 0.5228 | 0.3582 | 0.618 |
| mls3rduh_estar | 15 nt packed + bio projection | 0.5206 | 0.3584 | 0.611 |
| greedyhash_estar | 30 bit, bit Hamming | 0.4710 | 0.3185 | 0.332 |
| greedyhash_estar | 15 nt pair-packed | 0.4676 | 0.3157 | 0.332 |
| greedyhash_estar | 15 nt packed + bio projection | 0.4592 | 0.3049 | 0.310 |
| hhch_estar | 30 bit, bit Hamming | 0.3899 | 0.2403 | 0.034 |
| hhch_estar | 15 nt pair-packed | 0.3906 | 0.2411 | 0.034 |
| hhch_estar | 15 nt packed + bio projection | 0.3904 | 0.2418 | 0.034 |
| oh_final | 30 bit, bit Hamming | 0.6237 | 0.4692 | 0.461 |
| oh_final | 15 nt pair-packed | 0.6211 | 0.4629 | 0.461 |
| oh_final | 15 nt packed + bio projection | 0.6093 | 0.4489 | 0.444 |
| cibhash_final | 30 bit, bit Hamming | 0.5932 | 0.4246 | 0.846 |
| cibhash_final | 15 nt pair-packed | 0.5670 | 0.3984 | 0.846 |
| cibhash_final | 15 nt packed + bio projection | 0.5548 | 0.3882 | 0.834 |
| sdc_paper_final | 30 bit, bit Hamming | 0.6320 | 0.4608 | 0.689 |
| sdc_paper_final | 15 nt pair-packed | 0.6109 | 0.4393 | 0.689 |
| sdc_paper_final | 15 nt packed + bio projection | 0.5959 | 0.4255 | 0.677 |
| bihalf_final | 30 bit, bit Hamming | 0.5869 | 0.4514 | 0.318 |
| bihalf_final | 15 nt pair-packed | 0.5822 | 0.4439 | 0.318 |
| bihalf_final | 15 nt packed + bio projection | 0.5767 | 0.4358 | 0.306 |
| cimon_final | 30 bit, bit Hamming | 0.5738 | 0.4316 | 0.549 |
| cimon_final | 15 nt pair-packed | 0.5666 | 0.4149 | 0.549 |
| cimon_final | 15 nt packed + bio projection | 0.5534 | 0.3991 | 0.527 |
| hhch_final | 30 bit, bit Hamming | 0.3885 | 0.2381 | 0.042 |
| hhch_final | 15 nt pair-packed | 0.3890 | 0.2388 | 0.042 |
| hhch_final | 15 nt packed + bio projection | 0.3886 | 0.2395 | 0.042 |

**Individual ranks, row set = 15 packbio baseline checkpoint rows + our 3 BIOG rows (each metric separately).**

- legacy: 1 crovca_estar 0.6320, 2 CURRENT_s42 0.6260, 3 CPD_s42 0.6171, 4 TC_s42_e044 0.6126, 5 oh_final 0.6093, 6 oh_estar 0.6088, 7 sdc_paper_final 0.5959, 8 sdc_paper_estar 0.5947, ...
- tie-aware: 1 CURRENT_s42 0.4692, 2 CPD_s42 0.4621, 3 crovca_estar 0.4611, 4 TC_s42_e044 0.4552, 5 oh_estar 0.4492, 6 oh_final 0.4489, 7 bihalf_estar 0.4367, 8 bihalf_final 0.4358, ...

## 2. A layer AP@R (R 5000, tie-aware) per axis

| model | code | O | O-p | A | L |
|---|---|---|---|---|---|
| CURRENT_s42 | BIOG | 0.4692 | 0.3771 | 0.2137 | 0.4096 |
| CPD_s42 | BIOG | 0.4621 | 0.3797 | 0.2123 | 0.4392 |
| TC_s42_e044 | BIOG | 0.4552 | 0.3582 | 0.2203 | 0.4034 |
| crovca_estar | bits | 0.5008 | 0.4632 | 0.2066 | 0.3990 |
| crovca_estar | pack | 0.4751 | 0.4413 | 0.2000 | 0.3832 |
| crovca_estar | packbio | 0.4611 | 0.4244 | 0.1951 | 0.3698 |
| sdc_paper_estar | bits | 0.4606 | 0.4284 | 0.2127 | 0.4008 |
| sdc_paper_estar | pack | 0.4394 | 0.4015 | 0.2028 | 0.3764 |
| sdc_paper_estar | packbio | 0.4241 | 0.3797 | 0.1970 | 0.3566 |
| oh_estar | bits | 0.4698 | 0.4114 | 0.2160 | 0.3766 |
| oh_estar | pack | 0.4634 | 0.4041 | 0.2119 | 0.3724 |
| oh_estar | packbio | 0.4492 | 0.3894 | 0.2062 | 0.3600 |
| cibhash_estar | bits | 0.4630 | 0.4152 | 0.2093 | 0.4044 |
| cibhash_estar | pack | 0.4353 | 0.3904 | 0.2005 | 0.3868 |
| cibhash_estar | packbio | 0.4222 | 0.3715 | 0.1985 | 0.3667 |
| bihalf_estar | bits | 0.4520 | 0.3576 | 0.2188 | 0.2981 |
| bihalf_estar | pack | 0.4446 | 0.3508 | 0.2185 | 0.2948 |
| bihalf_estar | packbio | 0.4367 | 0.3479 | 0.2166 | 0.2926 |
| cimon_estar | bits | 0.4323 | 0.3386 | 0.2081 | 0.2981 |
| cimon_estar | pack | 0.4153 | 0.3270 | 0.2044 | 0.2887 |
| cimon_estar | packbio | 0.3994 | 0.3155 | 0.2020 | 0.2801 |
| mls3rduh_estar | bits | 0.3621 | 0.2836 | 0.1899 | 0.2619 |
| mls3rduh_estar | pack | 0.3582 | 0.2721 | 0.1856 | 0.2575 |
| mls3rduh_estar | packbio | 0.3584 | 0.2644 | 0.1824 | 0.2477 |
| greedyhash_estar | bits | 0.3185 | 0.1790 | 0.1688 | 0.1869 |
| greedyhash_estar | pack | 0.3157 | 0.1749 | 0.1661 | 0.1812 |
| greedyhash_estar | packbio | 0.3049 | 0.1673 | 0.1624 | 0.1738 |
| hhch_estar | bits | 0.2403 | 0.0960 | 0.1259 | 0.1186 |
| hhch_estar | pack | 0.2411 | 0.0959 | 0.1258 | 0.1184 |
| hhch_estar | packbio | 0.2418 | 0.0942 | 0.1251 | 0.1167 |
| oh_final | bits | 0.4692 | 0.4119 | 0.2167 | 0.3778 |
| oh_final | pack | 0.4629 | 0.4046 | 0.2131 | 0.3734 |
| oh_final | packbio | 0.4489 | 0.3905 | 0.2072 | 0.3605 |
| cibhash_final | bits | 0.4246 | 0.3754 | 0.2009 | 0.3740 |
| cibhash_final | pack | 0.3984 | 0.3423 | 0.1926 | 0.3464 |
| cibhash_final | packbio | 0.3882 | 0.3233 | 0.1867 | 0.3291 |
| sdc_paper_final | bits | 0.4608 | 0.4284 | 0.2111 | 0.4024 |
| sdc_paper_final | pack | 0.4393 | 0.4015 | 0.2015 | 0.3780 |
| sdc_paper_final | packbio | 0.4255 | 0.3817 | 0.1955 | 0.3613 |
| bihalf_final | bits | 0.4514 | 0.3573 | 0.2186 | 0.2973 |
| bihalf_final | pack | 0.4439 | 0.3505 | 0.2184 | 0.2939 |
| bihalf_final | packbio | 0.4358 | 0.3477 | 0.2166 | 0.2920 |
| cimon_final | bits | 0.4316 | 0.3396 | 0.2087 | 0.2970 |
| cimon_final | pack | 0.4149 | 0.3281 | 0.2048 | 0.2881 |
| cimon_final | packbio | 0.3991 | 0.3167 | 0.2025 | 0.2800 |
| hhch_final | bits | 0.2381 | 0.0942 | 0.1277 | 0.1183 |
| hhch_final | pack | 0.2388 | 0.0940 | 0.1278 | 0.1181 |
| hhch_final | packbio | 0.2395 | 0.0917 | 0.1272 | 0.1152 |

**Named gaps (packbio rows; point values, no intervals).**

- CURRENT_s42 O-p: − crovca_estar -0.0473, − oh_estar -0.0123, − sdc_paper_estar -0.0027, − cibhash_estar +0.0056
- CURRENT_s42 L: − crovca_estar +0.0399, − oh_estar +0.0497, − sdc_paper_estar +0.0531, − cibhash_estar +0.0429
- CPD_s42 O-p: − crovca_estar -0.0447, − oh_estar -0.0097, − sdc_paper_estar -0.0000, − cibhash_estar +0.0082
- CPD_s42 L: − crovca_estar +0.0694, − oh_estar +0.0793, − sdc_paper_estar +0.0826, − cibhash_estar +0.0725

## 3. Bio projection of the baseline codes

| model | valid before (q / g) | mean edits (q / g) |
|---|---|---|
| crovca_estar | 0.653 / 0.619 | 0.486 / 0.535 |
| sdc_paper_estar | 0.649 / 0.663 | 0.474 / 0.469 |
| oh_estar | 0.628 / 0.616 | 0.550 / 0.558 |
| cibhash_estar | 0.600 / 0.597 | 0.596 / 0.597 |
| bihalf_estar | 0.664 / 0.677 | 0.409 / 0.391 |
| cimon_estar | 0.552 / 0.555 | 0.664 / 0.637 |
| mls3rduh_estar | 0.686 / 0.671 | 0.415 / 0.436 |
| greedyhash_estar | 0.810 / 0.807 | 0.232 / 0.231 |
| hhch_estar | 0.935 / 0.899 | 0.066 / 0.104 |
| oh_final | 0.626 / 0.616 | 0.553 / 0.559 |
| cibhash_final | 0.658 / 0.614 | 0.479 / 0.554 |
| sdc_paper_final | 0.675 / 0.666 | 0.441 / 0.469 |
| bihalf_final | 0.664 / 0.678 | 0.408 / 0.389 |
| cimon_final | 0.561 / 0.557 | 0.648 / 0.633 |
| hhch_final | 0.930 / 0.878 | 0.070 / 0.125 |

Post-hoc reproducibility appendix (current source hashes, projection settings, gaps): `REPRO_APPENDIX_posthoc_20261129.md`.
