# axes_v6 base (addendum T) — NUS: primary / C_condition / action / scene

Readings pre-registered in addendum T (n = 3 seeds, descriptive, no test; T = 0.15). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

Old S2cond K64apG0 (mixed-version captions, s2c tables; descriptive only) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.911 / +0.911 / +0.388 / +0.400 / 0.706; 43 +0.609 / +0.609 / +0.306 / +0.549 / 0.709; 44 +0.636 / +0.636 / +0.598 / +0.597 / 0.703

## N9 (V6K64apG0_N9 vs S2cK64G0OFF_N9; matched (reused: OFF smoke on the v6 cache bit-identical))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / old S2cond | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.644 [+0.576, +0.722] | 4 | +0.856 / +0.091 / +0.765 | +0.754 / +0.003 | +0.856 / +0.754 / +0.249 / +0.717 | 0.699 / 0.662 / 0.706 | 0.537 / 0.357 | 0.620 / 0.956 |
| 43 | +0.650 [+0.576, +0.711] | 4 | +0.723 / -0.138 / +0.861 | +0.627 / -0.058 | +0.723 / +0.627 / +0.680 / +0.571 | 0.710 / 0.665 / 0.709 | 0.548 / 0.356 | 0.607 / 0.954 |
| 44 | +0.592 [+0.523, +0.654] | 4 | +0.514 / +0.029 / +0.485 | +0.644 / +0.086 | +0.514 / +0.644 / +0.733 / +0.475 | 0.692 / 0.652 / 0.703 | 0.567 / 0.351 | 0.625 / 0.958 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.15): PASS — Δ codon +0.765, +0.861, +0.485; Δ codeword +0.586, +0.701, +0.384
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0365, +0.0454, +0.0405; text − old S2cond (mixed-version captions): -0.0072, +0.0014, -0.0110
- codebook-mean sibling S_obj: +0.043, -0.101, +0.060; S4: +0.209, +0.090, -0.056

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.427 / 0.392; advantage +0.091 / +0.010; text > OFF (own) 3/3
- condition: own 0.728 / 0.642; advantage +0.089 / -0.000; text > OFF (own) 3/3
- action: own 0.622 / 0.588; advantage +0.048 / -0.001; text > OFF (own) 3/3
- scene: own 0.523 / 0.465; advantage +0.096 / +0.004; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.698 -0.272 +0.037 -0.016
- text slot 2: -0.686 +0.675 -0.733 -0.560
- text slot 3: +0.002 -0.319 +0.554 -0.186
- text slot 4: -0.272 -0.248 -0.090 +0.588
- OFF  slot 1: -0.006 -0.016 -0.055 -0.055
- OFF  slot 2: +0.044 +0.010 +0.032 +0.058
- OFF  slot 3: -0.097 -0.026 -0.031 -0.067
- OFF  slot 4: +0.030 +0.029 +0.033 +0.048

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.711 / 0.679; codon_S4 +0.505 / +0.041; codon_Sobj +0.597 / +0.041; codon_R_C_condition +0.505 / +0.023; cos 0.644 / 0.972
- e009: mAP 0.700 / 0.660; codon_S4 +0.629 / +0.005; codon_Sobj +0.698 / -0.006; codon_R_C_condition +0.675 / +0.010; cos 0.617 / 0.956

Old S2cond K64apG0 (mixed-version captions, s2c tables; descriptive only) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.613 / +0.613 / +0.510 / +0.474 / 0.701; 43 +0.498 / +0.498 / +0.509 / +0.368 / 0.706; 44 +0.644 / +0.644 / +0.463 / +0.399 / 0.696

## N14 (V6K64apG0_N14 vs S2cK64G0OFF_N14; matched (reused: OFF smoke on the v6 cache bit-identical))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / old S2cond | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.565 [+0.501, +0.632] | 4 | +0.688 / +0.012 / +0.676 | +0.776 / -0.039 | +0.688 / +0.776 / +0.201 / +0.596 | 0.690 / 0.632 / 0.701 | 0.557 / 0.328 | 0.598 / 0.956 |
| 43 | +0.753 [+0.695, +0.818] | 4 | +1.028 / +0.085 / +0.943 | +0.702 / -0.024 | +1.028 / +0.702 / +0.630 / +0.652 | 0.699 / 0.638 / 0.706 | 0.547 / 0.319 | 0.579 / 0.957 |
| 44 | +0.590 [+0.537, +0.649] | 4 | +0.823 / +0.134 / +0.689 | +0.532 / -0.073 | +0.823 / +0.532 / +0.604 / +0.401 | 0.701 / 0.635 / 0.696 | 0.552 / 0.315 | 0.595 / 0.958 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.15): PASS — Δ codon +0.676, +0.943, +0.689; Δ codeword +0.575, +0.536, +0.684
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0583, +0.0611, +0.0658; text − old S2cond (mixed-version captions): -0.0108, -0.0073, +0.0051
- codebook-mean sibling S_obj: +0.245, -0.070, -0.135; S4: +0.146, +0.113, +0.110

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.434 / 0.382; advantage +0.101 / +0.003; text > OFF (own) 3/3
- condition: own 0.729 / 0.634; advantage +0.089 / -0.005; text > OFF (own) 3/3
- action: own 0.622 / 0.588; advantage +0.046 / +0.005; text > OFF (own) 3/3
- scene: own 0.531 / 0.457; advantage +0.103 / -0.000; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.846 -0.239 +0.231 -0.027
- text slot 2: -0.824 +0.670 -0.691 -0.495
- text slot 3: -0.112 -0.340 +0.478 -0.174
- text slot 4: -0.261 -0.256 -0.233 +0.550
- OFF  slot 1: +0.077 +0.043 +0.031 +0.014
- OFF  slot 2: -0.066 -0.045 -0.082 -0.029
- OFF  slot 3: -0.018 -0.012 +0.019 -0.008
- OFF  slot 4: -0.001 +0.012 +0.023 +0.018

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.712 / 0.676; codon_S4 +0.512 / -0.015; codon_Sobj +0.425 / -0.013; codon_R_C_condition +0.431 / +0.024; cos 0.642 / 0.973
- e009: mAP 0.704 / 0.651; codon_S4 +0.622 / +0.044; codon_Sobj +0.789 / +0.026; codon_R_C_condition +0.618 / -0.025; cos 0.586 / 0.969
- e014: mAP 0.697 / 0.635; codon_S4 +0.636 / +0.017; codon_Sobj +0.846 / +0.077; codon_R_C_condition +0.670 / -0.045; cos 0.591 / 0.957

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N9: sky slot 2 text 0.332 / OFF 0.222 (3/3); clouds slot 2 text 0.295 / OFF 0.215 (3/3); sunset slot 2 text 0.374 / OFF 0.201 (3/3) → P4 PASS
- N14: sky slot 2 text 0.304 / OFF 0.202 (3/3); clouds slot 2 text 0.281 / OFF 0.194 (3/3); sunset slot 2 text 0.361 / OFF 0.219 (3/3) → P4 PASS

## P5 axis permutation (1,2,3,0) at N9

- R[slot 4, primary] +0.568, +0.569, +0.805; R[slot 1, primary] -0.573, -0.615, -0.686 → FOLLOWS
- R[slot 1, condition] +0.723, +0.535, +0.462 vs R[slot 2, condition] -0.391, -0.328, -0.179 → new axis moves: True
- permuted matrix (mean): -0.625 +0.573 -0.707 -0.476 | -0.042 -0.299 +0.682 -0.244 | -0.190 -0.181 -0.303 +0.578 | +0.647 -0.216 +0.063 -0.020
- permuted val mAP@R: 0.697, 0.703, 0.694

