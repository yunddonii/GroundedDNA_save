# Stage S1 summary (dense-grounded routing keys; rules in PREREGISTRATION.md)

Cells found: 36 of 36. Deployed codes; codon R/S unless stated. Descriptive, n = 3 seeds, no test.

## coco (T 0.18; object axes primary_object, secondary_object; PRIMARY)

| length | seed | mAP@R S1b / S1d | unique S1b / S1d | dead S1b / S1d | S_obj codon S1b / S1d (Δ) | S codon S1b / S1d | S_obj codeword S1b / S1d | D7c deployed slot-1 S1b / S1d |
|---|---|---|---|---|---|---|---|---|
| N39 | 42 | 0.6186 / 0.6425 | 0.377 / 0.307 | 0.006 / 0.002 | +0.051 / +0.056 (+0.005) | +0.031 / +0.022 | -0.133 / -0.000 | 1.07 / 1.45 |
| N39 | 43 | 0.6290 / 0.6359 | 0.385 / 0.297 | 0.011 / 0.000 | +0.066 / -0.006 (-0.072) | +0.047 / +0.052 | -0.098 / +0.056 | 1.28 / 1.16 |
| N39 | 44 | 0.6270 / 0.6439 | 0.376 / 0.309 | 0.006 / 0.000 | -0.132 / +0.088 (+0.221) | -0.011 / +0.018 | -0.091 / +0.056 | 1.23 / 1.29 |
| N44 | 42 | 0.6368 / 0.6402 | 0.387 / 0.295 | 0.009 / 0.002 | +0.076 / +0.051 (-0.025) | +0.042 / +0.042 | +0.110 / -0.022 | 1.21 / 1.67 |
| N44 | 43 | 0.6367 / 0.6321 | 0.358 / 0.304 | 0.008 / 0.000 | +0.035 / +0.035 (+0.000) | +0.027 / +0.035 | -0.018 / -0.189 | 0.99 / 0.64 |
| N44 | 44 | 0.6272 / 0.6406 | 0.378 / 0.294 | 0.014 / 0.002 | -0.023 / +0.040 (+0.063) | +0.023 / +0.053 | +0.008 / +0.055 | 1.11 / 0.99 |

- N39: P-DELTA_obj {'deltas': [0.005, -0.0724, 0.2206], 'T': 0.18, 'pass': False} ; P-RET {'mAP_S1b': 0.6249, 'mAP_S1d': 0.6408, 'diff': 0.0159, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [True, False, True], 'pass': False} ; D7c grounding up 3/3 (deployed): False
- N44: P-DELTA_obj {'deltas': [-0.025, 0.0, 0.0634], 'T': 0.18, 'pass': False} ; P-RET {'mAP_S1b': 0.6336, 'mAP_S1d': 0.6376, 'diff': 0.0041, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [False, True, False], 'pass': False} ; D7c grounding up 3/3 (deployed): False
- B1n (S1b, N39) vs historical B1: s42 mAP 0.6375→0.6186, unique 0.385→0.377, S_obj +0.081→+0.051; s43 mAP 0.6439→0.6290, unique 0.383→0.385, S_obj +0.126→+0.066; s44 mAP 0.6331→0.6270, unique 0.392→0.376, S_obj -0.066→-0.132

## nus (T 0.15; object axes primary_object; replication)

| length | seed | mAP@R S1b / S1d | unique S1b / S1d | dead S1b / S1d | S_obj codon S1b / S1d (Δ) | S codon S1b / S1d | S_obj codeword S1b / S1d | D7c deployed slot-1 S1b / S1d |
|---|---|---|---|---|---|---|---|---|
| N4 | 42 | 0.7265 / 0.7294 | 0.556 / 0.470 | 0.025 / 0.013 | -0.094 / -0.016 (+0.078) | +0.034 / +0.053 | +0.079 / +0.120 | — |
| N4 | 43 | 0.7355 / 0.7284 | 0.544 / 0.482 | 0.048 / 0.011 | +0.102 / +0.075 (-0.027) | +0.064 / +0.008 | +0.245 / +0.105 | — |
| N4 | 44 | 0.7367 / 0.7321 | 0.550 / 0.511 | 0.048 / 0.008 | +0.076 / +0.058 (-0.019) | +0.077 / +0.138 | +0.005 / +0.092 | — |
| N9 | 42 | 0.7189 / 0.7212 | 0.541 / 0.450 | 0.045 / 0.000 | +0.032 / +0.044 (+0.012) | -0.032 / -0.016 | +0.021 / +0.174 | — |
| N9 | 43 | 0.7202 / 0.7228 | 0.543 / 0.459 | 0.052 / 0.005 | -0.057 / +0.066 (+0.122) | +0.049 / +0.003 | -0.666 / +0.281 | — |
| N9 | 44 | 0.7085 / 0.7218 | 0.548 / 0.474 | 0.053 / 0.005 | -0.308 / +0.214 (+0.522) | +0.061 / +0.098 | -0.289 / +0.060 | — |

- N4: P-DELTA_obj {'deltas': [0.0778, -0.0273, -0.0189], 'T': 0.15, 'pass': False} ; P-RET {'mAP_S1b': 0.7329, 'mAP_S1d': 0.73, 'diff': -0.0029, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [False, True, True], 'pass': False}
- N9: P-DELTA_obj {'deltas': [0.0123, 0.1223, 0.522], 'T': 0.15, 'pass': False} ; P-RET {'mAP_S1b': 0.7159, 'mAP_S1d': 0.7219, 'diff': 0.0061, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [False, False, True], 'pass': False}
- B1n (S1b, N4) vs historical B1: s42 mAP 0.7256→0.7265, unique 0.548→0.556, S_obj +0.087→-0.094; s43 mAP 0.7217→0.7355, unique 0.548→0.544, S_obj +0.159→+0.102; s44 mAP 0.7302→0.7367, unique 0.554→0.550, S_obj +0.098→+0.076

## flickr25k (T 0.1; object axes primary_object, secondary_object; reported only)

| length | seed | mAP@R S1b / S1d | unique S1b / S1d | dead S1b / S1d | S_obj codon S1b / S1d (Δ) | S codon S1b / S1d | S_obj codeword S1b / S1d | D7c deployed slot-1 S1b / S1d |
|---|---|---|---|---|---|---|---|---|
| N4 | 42 | 0.7614 / 0.7553 | 0.518 / 0.416 | 0.184 / 0.180 | +0.013 / +0.165 (+0.152) | -0.021 / +0.060 | -0.097 / +0.003 | — |
| N4 | 43 | 0.7507 / 0.7511 | 0.521 / 0.409 | 0.208 / 0.186 | +0.256 / +0.106 (-0.150) | +0.184 / -0.009 | +0.129 / -0.012 | — |
| N4 | 44 | 0.7402 / 0.7488 | 0.560 / 0.417 | 0.194 / 0.211 | +0.360 / +0.014 (-0.346) | +0.120 / +0.029 | +0.289 / +0.030 | — |
| N9 | 42 | 0.7363 / 0.7294 | 0.623 / 0.496 | 0.011 / 0.000 | -0.052 / +0.010 (+0.062) | +0.013 / +0.000 | -0.001 / -0.060 | — |
| N9 | 43 | 0.7430 / 0.7364 | 0.631 / 0.508 | 0.013 / 0.000 | +0.198 / +0.106 (-0.092) | +0.148 / +0.077 | +0.113 / +0.078 | — |
| N9 | 44 | 0.7378 / 0.7354 | 0.647 / 0.546 | 0.025 / 0.003 | +0.263 / +0.068 (-0.196) | +0.094 / +0.010 | +0.244 / +0.120 | — |

- N4: P-DELTA_obj {'deltas': [0.1516, -0.1505, -0.3459], 'T': 0.1, 'pass': False} ; P-RET {'mAP_S1b': 0.7508, 'mAP_S1d': 0.7517, 'diff': 0.001, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [False, False, False], 'pass': False}
- N9: P-DELTA_obj {'deltas': [0.0621, -0.0925, -0.1958], 'T': 0.1, 'pass': False} ; P-RET {'mAP_S1b': 0.7391, 'mAP_S1d': 0.7337, 'diff': -0.0053, 'verdict': 'pass'} ; P-HEALTH {'per_seed': [False, False, False], 'pass': False}
- B1n (S1b, N4) vs historical B1: s42 mAP 0.7569→0.7614, unique 0.557→0.518, S_obj +0.217→+0.013; s43 mAP 0.7474→0.7507, unique 0.554→0.521, S_obj +0.317→+0.256; s44 mAP 0.7405→0.7402, unique 0.563→0.560, S_obj +0.344→+0.360

