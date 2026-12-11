# Addendum W — FLICKR25K: v6 recipe on the filled cache (primary / C_condition / action / scene)

Readings pre-registered in addendum W (as T) (n = 3 seeds, descriptive, no test; T = 0.1). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

Unfilled v6 arm V6K64apG0PS (addendum U; 11 caption rows fewer; descriptive) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.950 / +0.950 / +0.150 / +0.514 / 0.751; 43 +0.526 / +0.526 / +0.322 / +0.473 / 0.755; 44 +0.746 / +0.746 / +0.306 / +0.421 / 0.736

## N4 (V6fK64apG0PS_N4 vs S2condK64G0OFF_N4; matched (reused; OFF smoke on the v6f cache checked))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / unfilled PS | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.423 [+0.380, +0.463] | 4 | +0.507 / -0.019 / +0.525 | +0.140 / +0.087 | +0.507 / +0.140 / +0.618 / +0.428 | 0.750 / 0.729 / 0.751 | 0.520 / 0.440 | 0.887 / 0.948 |
| 43 | +0.406 [+0.364, +0.455] | 4 | +0.627 / -0.176 / +0.804 | +0.110 / -0.049 | +0.627 / +0.110 / +0.374 / +0.511 | 0.762 / 0.734 / 0.755 | 0.519 / 0.443 | 0.892 / 0.948 |
| 44 | +0.467 [+0.425, +0.509] | 4 | +0.590 / -0.028 / +0.617 | +0.389 / -0.001 | +0.590 / +0.389 / +0.428 / +0.462 | 0.753 / 0.732 / 0.736 | 0.539 / 0.436 | 0.882 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +0.525, +0.804, +0.617; Δ codeword +0.441, +0.503, +0.588
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0212, +0.0283, +0.0217; text − unfilled PS (addendum U): -0.0006, +0.0066, +0.0169
- codebook-mean sibling S_obj: -0.240, +0.629, +0.448; S4: +0.192, +0.210, +0.085

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.384 / 0.357; advantage +0.054 / +0.002; text > OFF (own) 3/3
- condition: own 0.676 / 0.620; advantage +0.058 / -0.007; text > OFF (own) 3/3
- action: own 0.523 / 0.503; advantage +0.041 / -0.006; text > OFF (own) 2/3
- scene: own 0.510 / 0.492; advantage +0.050 / +0.019; text > OFF (own) 2/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.575 -0.112 +0.300 -0.109
- text slot 2: -0.864 +0.213 -0.757 -0.175
- text slot 3: +0.342 -0.131 +0.473 -0.270
- text slot 4: -0.389 +0.007 -0.261 +0.467
- OFF  slot 1: -0.074 +0.051 -0.025 +0.118
- OFF  slot 2: +0.018 +0.012 -0.015 -0.040
- OFF  slot 3: -0.065 -0.082 -0.136 -0.160
- OFF  slot 4: +0.077 +0.015 +0.151 +0.063

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.755 / 0.731; codon_S4 +0.432 / -0.034; codon_Sobj +0.575 / -0.074; codon_R_C_condition +0.213 / +0.012; cos 0.887 / 0.949

Unfilled v6 arm V6K64apG0PS (addendum U; 11 caption rows fewer; descriptive) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.675 / +0.675 / +0.409 / +0.439 / 0.759; 43 +0.722 / +0.722 / +0.281 / +0.463 / 0.757; 44 +1.022 / +1.022 / +0.522 / +0.326 / 0.739

## N9 (V6fK64apG0PS_N9 vs S2condK64G0OFF_N9; matched (reused; OFF smoke on the v6f cache checked))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / unfilled PS | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.481 [+0.431, +0.526] | 4 | +0.834 / -0.210 / +1.044 | +0.296 / -0.068 | +0.834 / +0.296 / +0.300 / +0.494 | 0.754 / 0.706 / 0.759 | 0.558 / 0.462 | 0.871 / 0.954 |
| 43 | +0.459 [+0.422, +0.506] | 4 | +0.580 / -0.017 / +0.597 | +0.228 / -0.036 | +0.580 / +0.228 / +0.458 / +0.571 | 0.751 / 0.714 / 0.757 | 0.591 / 0.480 | 0.844 / 0.955 |
| 44 | +0.562 [+0.521, +0.605] | 4 | +0.819 / -0.123 / +0.941 | +0.412 / -0.028 | +0.819 / +0.412 / +0.492 / +0.526 | 0.739 / 0.702 / 0.739 | 0.574 / 0.484 | 0.852 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +1.044, +0.597, +0.941; Δ codeword +0.551, +0.495, +0.524
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0476, +0.0376, +0.0368; text − unfilled PS (addendum U): -0.0049, -0.0054, -0.0007
- codebook-mean sibling S_obj: +0.710, +0.577, +0.948; S4: +0.149, +0.269, +0.304

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.415 / 0.375; advantage +0.081 / +0.003; text > OFF (own) 3/3
- condition: own 0.688 / 0.626; advantage +0.065 / -0.007; text > OFF (own) 3/3
- action: own 0.527 / 0.516; advantage +0.034 / -0.005; text > OFF (own) 3/3
- scene: own 0.538 / 0.497; advantage +0.086 / +0.009; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.744 -0.203 +0.378 -0.140
- text slot 2: -0.954 +0.312 -0.790 -0.217
- text slot 3: +0.156 -0.171 +0.417 -0.275
- text slot 4: -0.345 +0.018 -0.265 +0.530
- OFF  slot 1: -0.117 -0.008 +0.074 -0.020
- OFF  slot 2: -0.073 -0.044 -0.132 +0.029
- OFF  slot 3: +0.129 +0.044 +0.046 -0.064
- OFF  slot 4: +0.030 +0.007 -0.002 +0.046

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.754 / 0.732; codon_S4 +0.242 / -0.018; codon_Sobj +0.377 / +0.051; codon_R_C_condition +0.145 / -0.012; cos 0.983 / 0.983
- e009: mAP 0.748 / 0.707; codon_S4 +0.501 / -0.017; codon_Sobj +0.744 / -0.117; codon_R_C_condition +0.312 / -0.044; cos 0.856 / 0.954

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N4: sky slot 2 text 0.573 / OFF 0.387 (3/3); clouds slot 2 text 0.429 / OFF 0.328 (3/3); sunset slot 2 text 0.219 / OFF 0.200 (2/3); night slot 2 text 0.113 / OFF 0.102 (2/3) → P4 fail
- N9: sky slot 2 text 0.569 / OFF 0.360 (3/3); clouds slot 2 text 0.454 / OFF 0.332 (3/3); sunset slot 2 text 0.234 / OFF 0.233 (1/3); night slot 2 text 0.171 / OFF 0.094 (3/3) → P4 fail

## P5 axis permutation (1,2,3,0) at N4

- R[slot 4, primary] +0.696, +0.727, +0.808; R[slot 1, primary] -0.466, -0.707, -0.810 → FOLLOWS
- R[slot 1, condition] +0.324, +0.298, +0.234 vs R[slot 2, condition] -0.104, -0.171, -0.226 → new axis moves: True
- permuted matrix (mean): -0.661 +0.285 -0.549 -0.062 | +0.128 -0.167 +0.243 -0.146 | -0.524 +0.005 -0.211 +0.374 | +0.744 -0.159 +0.378 -0.231
- permuted val mAP@R: 0.742, 0.754, 0.737

