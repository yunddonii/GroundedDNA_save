# Addendum W — NUS: v6 recipe on the filled cache (primary / C_condition / action / scene)

Readings pre-registered in addendum W (as T) (n = 3 seeds, descriptive, no test; T = 0.15). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

Unfilled v6 arm V6K64apG0PS (addendum U; 11 caption rows fewer; descriptive) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +1.240 / +1.240 / +0.730 / +0.747 / 0.706; 43 +0.374 / +0.374 / +0.621 / +0.772 / 0.706; 44 +0.618 / +0.618 / +0.818 / +0.581 / 0.697

## N9 (V6fK64apG0PS_N9 vs S2cK64G0OFF_N9; matched (reused; OFF smoke on the v6f cache checked))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / unfilled PS | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.704 [+0.632, +0.776] | 4 | +0.718 / +0.091 / +0.627 | +0.822 / +0.003 | +0.718 / +0.822 / +0.695 / +0.579 | 0.701 / 0.662 / 0.706 | 0.566 / 0.357 | 0.689 / 0.956 |
| 43 | +0.799 [+0.726, +0.873] | 4 | +0.906 / -0.138 / +1.044 | +0.788 / -0.058 | +0.906 / +0.788 / +0.870 / +0.631 | 0.706 / 0.665 / 0.706 | 0.561 / 0.356 | 0.684 / 0.954 |
| 44 | +0.666 [+0.611, +0.726] | 4 | +0.540 / +0.029 / +0.510 | +0.729 / +0.086 | +0.540 / +0.729 / +0.693 / +0.702 | 0.700 / 0.652 / 0.697 | 0.558 / 0.351 | 0.706 / 0.958 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.15): PASS — Δ codon +0.627, +1.044, +0.510; Δ codeword +0.265, +0.909, +0.529
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0388, +0.0409, +0.0483; text − unfilled PS (addendum U): -0.0051, -0.0001, +0.0029
- codebook-mean sibling S_obj: +0.291, -0.055, +0.037; S4: +0.127, +0.013, +0.056

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.427 / 0.392; advantage +0.091 / +0.010; text > OFF (own) 3/3
- condition: own 0.748 / 0.642; advantage +0.112 / -0.000; text > OFF (own) 3/3
- action: own 0.636 / 0.588; advantage +0.064 / -0.001; text > OFF (own) 3/3
- scene: own 0.529 / 0.465; advantage +0.096 / +0.004; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.721 -0.320 -0.011 -0.088
- text slot 2: -0.790 +0.780 -0.830 -0.551
- text slot 3: +0.015 -0.381 +0.753 -0.182
- text slot 4: -0.261 -0.297 -0.231 +0.637
- OFF  slot 1: -0.006 -0.016 -0.055 -0.055
- OFF  slot 2: +0.044 +0.010 +0.032 +0.058
- OFF  slot 3: -0.097 -0.026 -0.031 -0.067
- OFF  slot 4: +0.030 +0.029 +0.033 +0.048

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.716 / 0.679; codon_S4 +0.634 / +0.041; codon_Sobj +0.636 / +0.041; codon_R_C_condition +0.608 / +0.023; cos 0.753 / 0.972
- e009: mAP 0.702 / 0.660; codon_S4 +0.723 / +0.005; codon_Sobj +0.721 / -0.006; codon_R_C_condition +0.780 / +0.010; cos 0.693 / 0.956

Unfilled v6 arm V6K64apG0PS (addendum U; 11 caption rows fewer; descriptive) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.911 / +0.911 / +0.848 / +0.876 / 0.694; 43 +0.917 / +0.917 / +0.562 / +0.777 / 0.696; 44 +0.667 / +0.667 / +0.623 / +0.571 / 0.694

## N14 (V6fK64apG0PS_N14 vs S2cK64G0OFF_N14; matched (reused; OFF smoke on the v6f cache checked))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / unfilled PS | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.724 [+0.649, +0.803] | 4 | +0.848 / +0.012 / +0.837 | +0.701 / -0.039 | +0.848 / +0.701 / +0.485 / +0.864 | 0.688 / 0.632 / 0.694 | 0.563 / 0.328 | 0.689 / 0.956 |
| 43 | +0.632 [+0.583, +0.685] | 4 | +0.678 / +0.085 / +0.593 | +0.649 / -0.024 | +0.678 / +0.649 / +0.503 / +0.699 | 0.684 / 0.638 / 0.696 | 0.572 / 0.319 | 0.670 / 0.957 |
| 44 | +0.567 [+0.506, +0.624] | 4 | +0.589 / +0.134 / +0.455 | +0.610 / -0.073 | +0.589 / +0.610 / +0.425 / +0.641 | 0.696 / 0.635 / 0.694 | 0.554 / 0.315 | 0.689 / 0.958 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.15): PASS — Δ codon +0.837, +0.593, +0.455; Δ codeword +0.651, +0.285, +0.240
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0558, +0.0466, +0.0614; text − unfilled PS (addendum U): -0.0065, -0.0117, +0.0024
- codebook-mean sibling S_obj: +0.548, -0.192, +0.372; S4: +0.089, +0.062, +0.103

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.433 / 0.382; advantage +0.096 / +0.003; text > OFF (own) 3/3
- condition: own 0.737 / 0.634; advantage +0.099 / -0.005; text > OFF (own) 3/3
- action: own 0.645 / 0.588; advantage +0.064 / +0.005; text > OFF (own) 3/3
- scene: own 0.541 / 0.457; advantage +0.114 / -0.000; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.705 -0.322 +0.066 -0.074
- text slot 2: -0.807 +0.653 -0.858 -0.637
- text slot 3: -0.090 -0.334 +0.471 -0.273
- text slot 4: -0.093 -0.156 +0.071 +0.735
- OFF  slot 1: +0.077 +0.043 +0.031 +0.014
- OFF  slot 2: -0.066 -0.045 -0.082 -0.029
- OFF  slot 3: -0.018 -0.012 +0.019 -0.008
- OFF  slot 4: -0.001 +0.012 +0.023 +0.018

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.718 / 0.676; codon_S4 +0.652 / -0.015; codon_Sobj +0.780 / -0.013; codon_R_C_condition +0.696 / +0.024; cos 0.770 / 0.973
- e009: mAP 0.703 / 0.651; codon_S4 +0.617 / +0.044; codon_Sobj +0.755 / +0.026; codon_R_C_condition +0.676 / -0.025; cos 0.705 / 0.969
- e014: mAP 0.690 / 0.635; codon_S4 +0.641 / +0.017; codon_Sobj +0.705 / +0.077; codon_R_C_condition +0.653 / -0.045; cos 0.683 / 0.957

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N9: sky slot 2 text 0.350 / OFF 0.222 (3/3); clouds slot 2 text 0.313 / OFF 0.215 (3/3); sunset slot 2 text 0.417 / OFF 0.201 (3/3) → P4 PASS
- N14: sky slot 2 text 0.318 / OFF 0.202 (3/3); clouds slot 2 text 0.279 / OFF 0.194 (3/3); sunset slot 2 text 0.409 / OFF 0.219 (3/3) → P4 PASS

## P5 axis permutation (1,2,3,0) at N9

- R[slot 4, primary] +0.771, +0.532, +0.791; R[slot 1, primary] -0.764, -0.723, -0.788 → FOLLOWS
- R[slot 1, condition] +0.774, +0.742, +0.684 vs R[slot 2, condition] -0.370, -0.418, -0.350 → new axis moves: True
- permuted matrix (mean): -0.758 +0.733 -0.747 -0.547 | -0.021 -0.379 +0.641 -0.376 | -0.190 -0.238 -0.331 +0.759 | +0.698 -0.311 +0.147 -0.083
- permuted val mAP@R: 0.694, 0.698, 0.699

