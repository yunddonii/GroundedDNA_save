# Stage PD addendum P — FLICKR25K: slot 2 = C_condition

Readings pre-registered in addendum P (n = 3 seeds, descriptive, no test; T = 0.1). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

## N4 (S2condK64apG0_N4 vs S2condK64G0OFF_N4; matched (run on s2cond; OFF reads no captions))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / activity / scene | mAP@R text / OFF / old S2c | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.113 [+0.067, +0.158] | 4 | +0.207 / -0.020 / +0.227 | +0.091 / +0.013 | +0.207 / +0.091 / +0.134 / +0.021 | 0.759 / 0.729 / — | 0.500 / 0.440 | 0.891 / 0.948 |
| 43 | +0.250 [+0.193, +0.289] | 4 | +0.268 / -0.168 / +0.436 | +0.267 / -0.100 | +0.268 / +0.267 / +0.291 / +0.173 | 0.765 / 0.734 / — | 0.530 / 0.443 | 0.853 / 0.948 |
| 44 | +0.110 [+0.062, +0.158] | 4 | +0.141 / +0.007 / +0.134 | +0.044 / -0.023 | +0.141 / +0.044 / +0.045 / +0.209 | 0.744 / 0.732 / — | 0.550 / 0.436 | 0.870 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +0.227, +0.436, +0.134; Δ codeword +0.141, +0.410, +0.219
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0306, +0.0314, +0.0126; text − old S2c (secondary axis): +nan, +nan, +nan
- codebook-mean sibling S_obj: +0.079, +0.608, -0.162; S4: +0.144, +0.223, +0.013

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.484 / 0.479; advantage +0.044 / +0.013; text > OFF (own) 2/3
- condition: own 0.627 / 0.611; advantage +0.017 / -0.001; text > OFF (own) 3/3
- activity: own 0.355 / 0.342; advantage +0.008 / -0.014; text > OFF (own) 2/3
- scene: own 0.389 / 0.386; advantage +0.030 / +0.017; text > OFF (own) 2/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / activity / scene), mean over seeds:

- text slot 1: +0.205 -0.100 +0.060 -0.043
- text slot 2: -0.289 +0.134 -0.174 -0.164
- text slot 3: +0.224 -0.039 +0.156 +0.057
- text slot 4: -0.207 -0.007 -0.073 +0.134
- OFF  slot 1: -0.060 +0.064 -0.103 +0.026
- OFF  slot 2: +0.020 -0.037 +0.029 +0.018
- OFF  slot 3: -0.062 -0.040 -0.054 -0.140
- OFF  slot 4: +0.058 +0.006 +0.099 +0.085

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.756 / 0.731; codon_S4 +0.158 / -0.017; codon_Sobj +0.205 / -0.060; codon_R_C_condition +0.134 / -0.037; cos 0.871 / 0.949

## N9 (S2condK64apG0_N9 vs S2condK64G0OFF_N9; matched (run on s2cond; OFF reads no captions))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(condition) text / OFF | R primary / condition / activity / scene | mAP@R text / OFF / old S2c | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.193 [+0.142, +0.247] | 3 | +0.589 / -0.166 / +0.755 | +0.213 / -0.018 | +0.589 / +0.213 / -0.218 / +0.189 | 0.734 / 0.706 / — | 0.589 / 0.462 | 0.838 / 0.954 |
| 43 | +0.258 [+0.215, +0.307] | 3 | +0.601 / -0.014 / +0.615 | +0.334 / -0.051 | +0.601 / +0.334 / -0.138 / +0.234 | 0.744 / 0.714 / — | 0.597 / 0.480 | 0.811 / 0.955 |
| 44 | +0.272 [+0.223, +0.320] | 4 | +0.389 / -0.114 / +0.503 | +0.253 / -0.040 | +0.389 / +0.253 / +0.162 / +0.284 | 0.742 / 0.702 / — | 0.593 / 0.484 | 0.828 / 0.952 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.1): PASS — Δ codon +0.755, +0.615, +0.503; Δ codeword +0.329, +0.598, +0.352
- P3 (R(condition) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0282, +0.0307, +0.0400; text − old S2c (secondary axis): +nan, +nan, +nan
- codebook-mean sibling S_obj: +0.040, +0.859, +0.244; S4: +0.115, +0.202, +0.139

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.521 / 0.502; advantage +0.072 / +0.010; text > OFF (own) 3/3
- condition: own 0.653 / 0.614; advantage +0.047 / -0.007; text > OFF (own) 3/3
- activity: own 0.352 / 0.355; advantage -0.008 / -0.010; text > OFF (own) 1/3
- scene: own 0.403 / 0.393; advantage +0.037 / +0.009; text > OFF (own) 2/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / condition / activity / scene), mean over seeds:

- text slot 1: +0.526 -0.171 +0.293 -0.039
- text slot 2: -0.523 +0.266 -0.154 -0.253
- text slot 3: -0.058 -0.160 -0.065 +0.021
- text slot 4: -0.093 +0.031 -0.130 +0.236
- OFF  slot 1: -0.098 +0.014 -0.011 -0.024
- OFF  slot 2: -0.081 -0.036 -0.086 +0.013
- OFF  slot 3: +0.118 +0.020 +0.054 -0.038
- OFF  slot 4: +0.036 +0.000 +0.030 +0.042

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(condition), slot cos

- e004: mAP 0.749 / 0.732; codon_S4 +0.119 / -0.008; codon_Sobj +0.204 / +0.063; codon_R_C_condition +0.113 / +0.007; cos 0.914 / 0.983
- e009: mAP 0.740 / 0.707; codon_S4 +0.241 / -0.010; codon_Sobj +0.526 / -0.098; codon_R_C_condition +0.266 / -0.036; cos 0.826 / 0.954

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N4: sky slot 2 text 0.435 / OFF 0.387 (2/3); clouds slot 2 text 0.424 / OFF 0.328 (3/3); sunset slot 2 text 0.210 / OFF 0.200 (1/3); night slot 2 text 0.163 / OFF 0.102 (3/3) → P4 fail
- N9: sky slot 2 text 0.516 / OFF 0.360 (3/3); clouds slot 2 text 0.470 / OFF 0.332 (3/3); sunset slot 2 text 0.234 / OFF 0.233 (2/3); night slot 2 text 0.182 / OFF 0.094 (3/3) → P4 fail

## P5 axis permutation (1,2,3,0) at N4

- R[slot 4, primary] +0.614, +0.520, +0.325; R[slot 1, primary] -0.314, -0.582, -0.775 → FOLLOWS
- R[slot 1, condition] +0.226, +0.236, -0.001 vs R[slot 2, condition] -0.038, -0.179, -0.056 → new axis moves: True
- permuted matrix (mean): -0.557 +0.154 -0.378 -0.246 | +0.154 -0.091 +0.210 +0.051 | -0.264 +0.050 -0.132 +0.199 | +0.486 -0.133 +0.211 -0.034
- permuted val mAP@R: 0.774, 0.759, 0.752

