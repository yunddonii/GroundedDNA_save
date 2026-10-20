# Stage PD addendum P — COCO: slot 2 = C_other_things

Readings pre-registered in addendum P (n = 3 seeds, descriptive, no test; T = 0.18). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

## N44 (S2listK64apG0_N44 vs S2cK64G0OFF_N44; matched)

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(other_things) text / OFF | R primary / other_things / activity / scene | mAP@R text / OFF / old S2c | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.165 [+0.114, +0.205] | 2 | +0.206 / +0.015 / +0.191 | -0.102 / -0.019 | +0.514 / -0.102 / -0.205 / +0.454 | 0.621 / 0.515 / 0.625 | 0.415 / 0.221 | 0.694 / 0.944 |
| 43 | +0.213 [+0.163, +0.258] | 4 | +0.298 / +0.012 / +0.286 | +0.244 / -0.059 | +0.352 / +0.244 / +0.103 / +0.152 | 0.602 / 0.520 / 0.606 | 0.409 / 0.219 | 0.704 / 0.946 |
| 44 | +0.244 [+0.189, +0.290] | 4 | +0.311 / -0.004 / +0.315 | +0.102 / -0.032 | +0.521 / +0.102 / +0.007 / +0.346 | 0.622 / 0.517 / 0.608 | 0.415 / 0.213 | 0.703 / 0.943 |

- P1 (P-A3): fail {42: False, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.18): PASS — Δ codon +0.191, +0.286, +0.315; Δ codeword +0.221, +0.274, +0.372
- P3 (R(other_things) > 0 and > OFF): fail
- retrieval Δ mAP@R text − OFF: +0.1059, +0.0823, +0.1050; text − old S2c (secondary axis): -0.0034, -0.0036, +0.0133
- codebook-mean sibling S_obj: +0.069, -0.160, -0.074; S4: +0.020, +0.105, -0.048

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.629 / 0.535; advantage +0.092 / +0.002; text > OFF (own) 3/3
- other_things: own 0.489 / 0.445; advantage +0.010 / -0.005; text > OFF (own) 3/3
- activity: own 0.470 / 0.408; advantage +0.025 / -0.007; text > OFF (own) 3/3
- scene: own 0.579 / 0.462; advantage +0.064 / +0.003; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / other_things / activity / scene), mean over seeds:

- text slot 1: +0.462 -0.198 +0.077 -0.301
- text slot 2: -0.128 +0.081 -0.003 +0.024
- text slot 3: -0.098 -0.088 -0.031 -0.100
- text slot 4: -0.326 +0.172 -0.054 +0.317
- OFF  slot 1: +0.051 +0.045 -0.004 +0.013
- OFF  slot 2: -0.059 -0.036 -0.012 +0.005
- OFF  slot 3: +0.020 +0.019 -0.013 -0.026
- OFF  slot 4: -0.017 -0.030 +0.023 +0.008

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(other_things), slot cos

- e004: mAP 0.608 / 0.575; codon_S4 +0.062 / -0.008; codon_Sobj +0.089 / +0.008; codon_R_C_other_things +0.024 / +0.022; cos 0.939 / 0.997
- e009: mAP 0.617 / 0.559; codon_S4 +0.127 / +0.003; codon_Sobj +0.186 / +0.008; codon_R_C_other_things +0.069 / +0.012; cos 0.901 / 0.997
- e014: mAP 0.625 / 0.544; codon_S4 +0.158 / -0.000; codon_Sobj +0.228 / -0.027; codon_R_C_other_things +0.063 / -0.054; cos 0.874 / 0.997
- e019: mAP 0.629 / 0.532; codon_S4 +0.214 / -0.009; codon_Sobj +0.276 / -0.021; codon_R_C_other_things +0.104 / -0.044; cos 0.838 / 0.997
- e024: mAP 0.628 / 0.525; codon_S4 +0.204 / -0.006; codon_Sobj +0.250 / +0.006; codon_R_C_other_things +0.129 / -0.007; cos 0.792 / 0.995
- e029: mAP 0.624 / 0.519; codon_S4 +0.207 / -0.021; codon_Sobj +0.303 / -0.033; codon_R_C_other_things +0.127 / -0.071; cos 0.748 / 0.990
- e034: mAP 0.624 / 0.517; codon_S4 +0.213 / -0.022; codon_Sobj +0.272 / -0.021; codon_R_C_other_things -0.005 / -0.070; cos 0.722 / 0.975
- e039: mAP 0.614 / 0.519; codon_S4 +0.211 / -0.008; codon_Sobj +0.252 / +0.013; codon_R_C_other_things +0.019 / -0.060; cos 0.706 / 0.957
- e044: mAP 0.615 / 0.517; codon_S4 +0.207 / +0.002; codon_Sobj +0.272 / +0.007; codon_R_C_other_things +0.081 / -0.036; cos 0.700 / 0.944

## N39 (S2listK64apG0_N39 vs S2cK64G0OFF_N44; OFF = the N44 run's e039 (N44 epsilon schedule))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(other_things) text / OFF | R primary / other_things / activity / scene | mAP@R text / OFF / old S2c | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.239 [+0.179, +0.290] | 3 | +0.222 / +0.011 / +0.211 | -0.105 / -0.055 | +0.549 / -0.105 / +0.150 / +0.363 | 0.628 / 0.523 / 0.616 | 0.428 / 0.209 | 0.705 / 0.956 |
| 43 | +0.207 [+0.154, +0.254] | 3 | +0.235 / +0.045 / +0.190 | +0.160 / -0.054 | +0.310 / +0.160 / -0.013 / +0.373 | 0.601 / 0.515 / 0.622 | 0.411 / 0.200 | 0.697 / 0.961 |
| 44 | +0.252 [+0.200, +0.291] | 4 | +0.401 / -0.019 / +0.420 | +0.277 / -0.070 | +0.525 / +0.277 / +0.032 / +0.174 | 0.616 / 0.518 / 0.622 | 0.418 / 0.206 | 0.698 / 0.955 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.18): PASS — Δ codon +0.211, +0.190, +0.420; Δ codeword +0.251, +0.268, +0.466
- P3 (R(other_things) > 0 and > OFF): fail
- retrieval Δ mAP@R text − OFF: +0.1053, +0.0863, +0.0979; text − old S2c (secondary axis): +0.0118, -0.0203, -0.0060
- codebook-mean sibling S_obj: +0.077, -0.011, -0.076; S4: -0.064, -0.051, +0.046

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.619 / 0.539; advantage +0.085 / +0.002; text > OFF (own) 3/3
- other_things: own 0.495 / 0.446; advantage +0.016 / -0.006; text > OFF (own) 3/3
- activity: own 0.477 / 0.419; advantage +0.037 / +0.002; text > OFF (own) 3/3
- scene: own 0.580 / 0.468; advantage +0.065 / +0.007; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / other_things / activity / scene), mean over seeds:

- text slot 1: +0.461 -0.203 +0.102 -0.277
- text slot 2: -0.202 +0.111 -0.121 +0.023
- text slot 3: -0.049 -0.025 +0.056 -0.107
- text slot 4: -0.302 +0.089 -0.052 +0.303
- OFF  slot 1: +0.085 +0.023 +0.021 +0.026
- OFF  slot 2: -0.122 -0.060 -0.058 -0.057
- OFF  slot 3: +0.016 +0.057 -0.042 +0.043
- OFF  slot 4: +0.013 -0.022 +0.072 -0.014

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(other_things), slot cos

- e004: mAP 0.609 / 0.575; codon_S4 +0.081 / -0.008; codon_Sobj +0.141 / +0.008; codon_R_C_other_things +0.037 / +0.022; cos 0.937 / 0.997
- e009: mAP 0.617 / 0.559; codon_S4 +0.111 / +0.003; codon_Sobj +0.181 / +0.008; codon_R_C_other_things +0.064 / +0.012; cos 0.900 / 0.997
- e014: mAP 0.620 / 0.544; codon_S4 +0.167 / -0.000; codon_Sobj +0.238 / -0.027; codon_R_C_other_things +0.046 / -0.054; cos 0.865 / 0.997
- e019: mAP 0.626 / 0.532; codon_S4 +0.199 / -0.009; codon_Sobj +0.267 / -0.021; codon_R_C_other_things +0.058 / -0.044; cos 0.814 / 0.997
- e024: mAP 0.625 / 0.525; codon_S4 +0.202 / -0.006; codon_Sobj +0.291 / +0.006; codon_R_C_other_things +0.094 / -0.007; cos 0.767 / 0.995
- e029: mAP 0.623 / 0.519; codon_S4 +0.220 / -0.021; codon_Sobj +0.294 / -0.033; codon_R_C_other_things +0.062 / -0.071; cos 0.723 / 0.990
- e034: mAP 0.616 / 0.517; codon_S4 +0.210 / -0.022; codon_Sobj +0.253 / -0.021; codon_R_C_other_things +0.059 / -0.070; cos 0.706 / 0.975
- e039: mAP 0.615 / 0.519; codon_S4 +0.233 / -0.008; codon_Sobj +0.286 / +0.013; codon_R_C_other_things +0.111 / -0.060; cos 0.700 / 0.957

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N44: mean over 80 categories, slot 2 text 0.2605, 0.2665, 0.2630 / OFF 0.1783, 0.1866, 0.1743 → P4 PASS
- N39: mean over 80 categories, slot 2 text 0.2532, 0.2656, 0.2586 / OFF 0.1849, 0.1720, 0.1746 → P4 PASS

## P5 axis permutation (1,2,3,0) at N44

- R[slot 4, primary] +0.567, +0.349, +0.816; R[slot 1, primary] -0.294, -0.388, -0.301 → FOLLOWS
- R[slot 1, other_things] -0.017, +0.152, +0.046 vs R[slot 2, other_things] +0.046, +0.023, -0.191 → new axis moves: False
- permuted matrix (mean): -0.328 +0.060 -0.204 -0.052 | -0.040 -0.040 -0.003 -0.083 | -0.366 +0.052 -0.061 +0.298 | +0.577 -0.086 +0.227 -0.214
- permuted val mAP@R: 0.617, 0.613, 0.604

