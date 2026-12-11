# axes_v6 base (addendum T) — FLICKR25K: primary / C_condition / action / scene

Readings pre-registered in addendum T (n = 3 seeds, descriptive, no test; T = 0.1). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

Old S2cond K64apG0 (mixed-version captions, s2c tables; descriptive only) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.207 / +0.207 / +0.091 / +0.021 / 0.759; 43 +0.268 / +0.268 / +0.267 / +0.173 / 0.765; 44 +0.141 / +0.141 / +0.044 / +0.209 / 0.744

## N4 (V6K64apG0_N4 vs S2condK64G0OFF_N4; matched (reused: OFF smoke on the v6 cache bit-identical))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / old S2cond | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.271 [+0.226, +0.323] | 4 | +0.311 / -0.019 / +0.330 | +0.229 / +0.087 | +0.311 / +0.229 / +0.120 / +0.422 | 0.759 / 0.729 / 0.759 | 0.526 / 0.440 | 0.855 / 0.948 |
| 43 | +0.280 [+0.241, +0.322] | 4 | +0.525 / -0.176 / +0.702 | +0.106 / -0.049 | +0.525 / +0.106 / +0.230 / +0.259 | 0.757 / 0.734 / 0.765 | 0.512 / 0.443 | 0.874 / 0.948 |
| 44 | +0.437 [+0.391, +0.489] | 4 | +0.579 / -0.026 / +0.605 | +0.282 / -0.001 | +0.579 / +0.282 / +0.309 / +0.578 | 0.744 / 0.732 / 0.744 | 0.553 / 0.436 | 0.861 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +0.330, +0.702, +0.605; Δ codeword +0.180, +0.324, +0.447
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0304, +0.0231, +0.0120; text − old S2cond (mixed-version captions): -0.0002, -0.0083, -0.0006
- codebook-mean sibling S_obj: +0.323, +0.499, +0.338; S4: +0.199, +0.157, +0.102

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.377 / 0.357; advantage +0.052 / +0.002; text > OFF (own) 3/3
- condition: own 0.646 / 0.620; advantage +0.033 / -0.007; text > OFF (own) 3/3
- action: own 0.512 / 0.503; advantage +0.029 / -0.006; text > OFF (own) 2/3
- scene: own 0.504 / 0.492; advantage +0.052 / +0.019; text > OFF (own) 2/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.472 -0.162 +0.233 -0.094
- text slot 2: -0.357 +0.206 -0.367 -0.177
- text slot 3: +0.118 -0.171 +0.220 -0.226
- text slot 4: -0.372 +0.095 -0.158 +0.420
- OFF  slot 1: -0.074 +0.051 -0.025 +0.118
- OFF  slot 2: +0.017 +0.012 -0.015 -0.040
- OFF  slot 3: -0.065 -0.083 -0.136 -0.160
- OFF  slot 4: +0.077 +0.015 +0.151 +0.063

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.753 / 0.731; codon_S4 +0.329 / -0.034; codon_Sobj +0.472 / -0.074; codon_R_C_condition +0.206 / +0.012; cos 0.863 / 0.949

Old S2cond K64apG0 (mixed-version captions, s2c tables; descriptive only) per seed: S_obj / R primary / condition / scene / mAP@R: 42 +0.589 / +0.589 / +0.213 / +0.189 / 0.734; 43 +0.601 / +0.601 / +0.334 / +0.234 / 0.744; 44 +0.389 / +0.389 / +0.253 / +0.284 / 0.742

## N9 (V6K64apG0_N9 vs S2condK64G0OFF_N9; matched (reused: OFF smoke on the v6 cache bit-identical))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / action / scene | mAP@R text / OFF / old S2cond | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.404 [+0.356, +0.441] | 4 | +0.688 / -0.211 / +0.899 | +0.256 / -0.068 | +0.688 / +0.256 / +0.324 / +0.348 | 0.742 / 0.706 / 0.734 | 0.604 / 0.462 | 0.806 / 0.954 |
| 43 | +0.456 [+0.403, +0.507] | 4 | +0.743 / -0.018 / +0.761 | +0.234 / -0.036 | +0.743 / +0.234 / +0.315 / +0.532 | 0.749 / 0.714 / 0.744 | 0.631 / 0.480 | 0.798 / 0.955 |
| 44 | +0.519 [+0.473, +0.564] | 4 | +0.798 / -0.124 / +0.921 | +0.290 / -0.028 | +0.798 / +0.290 / +0.305 / +0.683 | 0.742 / 0.702 / 0.742 | 0.622 / 0.484 | 0.810 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +0.899, +0.761, +0.921; Δ codeword +0.396, +0.656, +0.645
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0356, +0.0358, +0.0398; text − old S2cond (mixed-version captions): +0.0074, +0.0051, -0.0002
- codebook-mean sibling S_obj: +0.107, +0.284, +0.344; S4: +0.173, +0.097, +0.216

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.395 / 0.376; advantage +0.072 / +0.003; text > OFF (own) 3/3
- condition: own 0.678 / 0.626; advantage +0.058 / -0.007; text > OFF (own) 3/3
- action: own 0.515 / 0.516; advantage +0.026 / -0.005; text > OFF (own) 2/3
- scene: own 0.521 / 0.497; advantage +0.069 / +0.009; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / action / scene), mean over seeds:

- text slot 1: +0.743 -0.125 +0.236 -0.096
- text slot 2: -0.703 +0.260 -0.509 -0.332
- text slot 3: +0.016 -0.246 +0.315 -0.205
- text slot 4: -0.356 +0.072 -0.156 +0.521
- OFF  slot 1: -0.118 -0.008 +0.074 -0.020
- OFF  slot 2: -0.073 -0.044 -0.132 +0.029
- OFF  slot 3: +0.129 +0.044 +0.047 -0.064
- OFF  slot 4: +0.030 +0.007 -0.002 +0.046

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.745 / 0.732; codon_S4 +0.226 / -0.018; codon_Sobj +0.217 / +0.051; codon_R_C_condition +0.134 / -0.012; cos 0.896 / 0.983
- e009: mAP 0.744 / 0.707; codon_S4 +0.459 / -0.017; codon_Sobj +0.743 / -0.118; codon_R_C_condition +0.260 / -0.044; cos 0.805 / 0.954

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N4: sky slot 2 text 0.480 / OFF 0.387 (3/3); clouds slot 2 text 0.431 / OFF 0.328 (3/3); sunset slot 2 text 0.218 / OFF 0.200 (2/3); night slot 2 text 0.116 / OFF 0.102 (2/3) → P4 fail
- N9: sky slot 2 text 0.524 / OFF 0.360 (3/3); clouds slot 2 text 0.492 / OFF 0.332 (3/3); sunset slot 2 text 0.215 / OFF 0.233 (1/3); night slot 2 text 0.149 / OFF 0.094 (3/3) → P4 fail

## P5 axis permutation (1,2,3,0) at N4

- R[slot 4, primary] +0.485, +0.522, +0.586; R[slot 1, primary] -0.600, -0.591, -0.751 → FOLLOWS
- R[slot 1, condition] +0.301, +0.161, +0.109 vs R[slot 2, condition] -0.201, -0.105, -0.053 → new axis moves: True
- permuted matrix (mean): -0.647 +0.190 -0.527 -0.154 | +0.280 -0.119 +0.425 -0.337 | -0.409 +0.055 -0.287 +0.453 | +0.531 -0.147 +0.235 -0.061
- permuted val mAP@R: 0.768, 0.746, 0.750

