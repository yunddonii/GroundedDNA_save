# Stage PD addendum N: plan step 2 (codon → word decoding) and the axis-permutation control

Deployed codes. Seeds 42 / 43 / 44. Descriptive, n = 3, no test.

## A. Codon → caption-word decoding (concept mAP on held-out rows; codon level unless stated)

| dataset | length | object-axis own-slot: text / OFF / Δ per seed | A1 (Δ ≥ .010) | own-slot advantage text per seed | Δ advantage per seed | A2 | reading |
|---|---|---|---|---|---|---|---|
| coco | N44 (pre-registered) | 0.593/0.504/+0.089; 0.571/0.499/+0.073; 0.572/0.492/+0.081 | 3/3 | +0.079 / +0.057 / +0.063 | +0.072 / +0.062 / +0.080 | pass | (a) step 2 passes |
| nus | N9 (pre-registered) | 0.470/0.447/+0.022; 0.498/0.446/+0.052; 0.484/0.454/+0.031 | 3/3 | +0.058 / +0.091 / +0.073 | +0.045 / +0.071 / +0.057 | pass | (a) step 2 passes |
| nus | N14 (reported) | 0.501/0.439/+0.062; 0.493/0.444/+0.048; 0.523/0.443/+0.080 | 3/3 | +0.063 / +0.090 / +0.101 | +0.063 / +0.063 / +0.092 | pass | (a) step 2 passes |
| coco | N39 (reported) | 0.584/0.514/+0.069; 0.566/0.509/+0.058; 0.583/0.496/+0.088 | 3/3 | +0.056 / +0.046 / +0.060 | +0.044 / +0.044 / +0.064 | pass | (a) step 2 passes |

Decoding matrices (codon, seed means; rows = slots 1–4, columns = primary / secondary / activity / scene):

- coco N44 text: 0.673 0.473 0.475 0.501 | 0.567 0.485 0.445 0.525 | 0.581 0.473 0.473 0.535 | 0.526 0.457 0.424 0.587
- coco N44 OFF:  0.555 0.447 0.418 0.465 | 0.556 0.442 0.412 0.468 | 0.556 0.452 0.410 0.467 | 0.557 0.453 0.427 0.468
- coco N44 shuffled floor (text): 0.218 0.208 0.166 0.145 | 0.218 0.243 0.170 0.148 | 0.214 0.227 0.159 0.140 | 0.222 0.233 0.171 0.139
- coco N44 scene axis own-slot text/OFF: 0.598/0.470; 0.587/0.454; 0.577/0.481; codeword-level Δ own (object): +0.072 / +0.069 / +0.088
- nus N9 text: 0.484 0.502 0.454 0.418 | 0.421 0.519 0.426 0.429 | 0.421 0.527 0.441 0.434 | 0.390 0.525 0.433 0.487
- nus N9 OFF:  0.449 0.525 0.428 0.438 | 0.430 0.514 0.439 0.431 | 0.440 0.521 0.430 0.432 | 0.429 0.527 0.428 0.433
- nus N9 shuffled floor (text): 0.138 0.326 0.258 0.161 | 0.146 0.314 0.265 0.161 | 0.143 0.322 0.253 0.154 | 0.147 0.308 0.265 0.148
- nus N9 scene axis own-slot text/OFF: 0.494/0.430; 0.486/0.435; 0.481/0.436; codeword-level Δ own (object): +0.031 / +0.058 / +0.052
- nus N14 text: 0.506 0.502 0.462 0.413 | 0.430 0.511 0.436 0.432 | 0.430 0.522 0.452 0.424 | 0.403 0.536 0.442 0.501
- nus N14 OFF:  0.442 0.515 0.432 0.423 | 0.426 0.510 0.428 0.431 | 0.435 0.515 0.433 0.428 | 0.429 0.513 0.431 0.427
- nus N14 shuffled floor (text): 0.140 0.312 0.249 0.168 | 0.151 0.315 0.270 0.156 | 0.146 0.319 0.253 0.156 | 0.148 0.307 0.263 0.147
- nus N14 scene axis own-slot text/OFF: 0.494/0.434; 0.508/0.430; 0.501/0.418; codeword-level Δ own (object): +0.064 / +0.063 / +0.092
- coco N39 text: 0.668 0.498 0.476 0.503 | 0.563 0.487 0.443 0.524 | 0.584 0.486 0.478 0.540 | 0.531 0.479 0.430 0.595
- coco N39 OFF:  0.563 0.438 0.413 0.469 | 0.558 0.449 0.415 0.465 | 0.561 0.449 0.422 0.473 | 0.560 0.452 0.433 0.476
- coco N39 shuffled floor (text): 0.203 0.225 0.163 0.146 | 0.222 0.233 0.162 0.144 | 0.212 0.218 0.159 0.141 | 0.224 0.239 0.164 0.142
- coco N39 scene axis own-slot text/OFF: 0.595/0.471; 0.596/0.470; 0.592/0.487; codeword-level Δ own (object): +0.074 / +0.059 / +0.086

## C. Axis-permutation control (codon-level slot × axis R; slot 4 now receives the primary-object caption, slot 3 the scene caption)

| dataset | R[slot 4, primary] permuted | R[slot 1, primary] permuted | R[slot 1, primary] unpermuted | FOLLOWS / STAYS | scene: R[slot 3] vs R[slot 4] permuted | mAP@R permuted vs unpermuted |
|---|---|---|---|---|---|---|
| coco | +0.480 / +0.499 / +0.546 | -0.204 / -0.331 / -0.378 | +0.420 / +0.679 / +0.176 | **FOLLOWS** | +0.239>-0.153 / +0.470>-0.478 / +0.443>-0.216 (follows) | 0.6206 vs 0.6129 |
| nus | +0.480 / +0.417 / +0.451 | -0.277 / -0.093 / -0.245 | +0.515 / +0.316 / +0.459 | **FOLLOWS** | +0.329>-0.175 / +0.205>-0.145 / +0.376>-0.251 (follows) | 0.7095 vs 0.7121 |

Slot × axis matrices (codon R, seed means; rows = slots 1–4, columns = primary / secondary / activity / scene):

- coco permuted:   -0.304 -0.063 -0.188 -0.144 | -0.032 +0.026 +0.128 -0.030 | -0.279 -0.008 -0.011 +0.384 | +0.509 +0.032 +0.055 -0.282
- coco unpermuted: +0.425 +0.083 +0.106 -0.190 | -0.157 +0.061 -0.142 -0.084 | -0.022 -0.009 +0.127 -0.069 | -0.344 -0.163 -0.119 +0.299
- nus permuted:   -0.205 +0.005 -0.143 -0.123 | -0.021 -0.011 +0.246 -0.028 | -0.308 -0.005 -0.345 +0.303 | +0.449 +0.007 +0.170 -0.191
- nus unpermuted: +0.430 +0.050 +0.162 -0.129 | -0.123 +0.070 -0.172 -0.117 | -0.154 -0.128 +0.131 -0.108 | -0.226 -0.003 -0.155 +0.313

Decoding of the permuted finals (codon; best slot per axis, 1-based; own-slot D under the SUPERVISED map slot4←primary, slot1←secondary, slot2←activity, slot3←scene):

- coco s42: best slot per axis [4, 3, 4, 3]; D[supervised slot] primary 0.683 (slot 1: 0.558), secondary 0.440 (slot 1: 0.440), activity 0.468 (slot 1: 0.439), scene 0.584 (slot 1: 0.517)
- coco s43: best slot per axis [4, 2, 2, 3]; D[supervised slot] primary 0.682 (slot 1: 0.563), secondary 0.483 (slot 1: 0.483), activity 0.481 (slot 1: 0.428), scene 0.586 (slot 1: 0.513)
- coco s44: best slot per axis [4, 4, 4, 3]; D[supervised slot] primary 0.668 (slot 1: 0.569), secondary 0.475 (slot 1: 0.475), activity 0.470 (slot 1: 0.438), scene 0.580 (slot 1: 0.503)
- nus s42: best slot per axis [4, 3, 4, 3]; D[supervised slot] primary 0.521 (slot 1: 0.423), secondary 0.509 (slot 1: 0.509), activity 0.448 (slot 1: 0.431), scene 0.505 (slot 1: 0.424)
- nus s43: best slot per axis [4, 1, 4, 3]; D[supervised slot] primary 0.509 (slot 1: 0.420), secondary 0.526 (slot 1: 0.526), activity 0.448 (slot 1: 0.438), scene 0.475 (slot 1: 0.406)
- nus s44: best slot per axis [4, 3, 2, 3]; D[supervised slot] primary 0.482 (slot 1: 0.427), secondary 0.512 (slot 1: 0.512), activity 0.463 (slot 1: 0.426), scene 0.495 (slot 1: 0.433)

Epoch curves of the permuted runs (seed means): R[slot 4, primary] / R[slot 1, primary] / R[slot 3, scene] / R[slot 4, scene]

- coco: e004: +0.17/-0.06/+0.06/-0.03; e009: +0.32/-0.00/+0.10/-0.06; e014: +0.35/-0.06/+0.12/-0.10; e019: +0.42/-0.16/+0.23/-0.22; e024: +0.40/-0.15/+0.20/-0.30; e029: +0.33/-0.02/+0.28/-0.31; e034: +0.40/-0.22/+0.29/-0.29; e039: +0.41/-0.21/+0.41/-0.39; e044: +0.51/-0.30/+0.38/-0.28
- nus: e004: +0.39/-0.12/+0.22/-0.16; e009: +0.45/-0.20/+0.30/-0.19
