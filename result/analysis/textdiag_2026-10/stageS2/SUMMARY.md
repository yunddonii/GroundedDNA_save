# Stage S2 summary: S2c (colour words) and S2n (colour stripped) against S1b, and S2c against S2n

Deployed codes; v3 captions as the A3 reference for every arm. Descriptive, n = 3 seeds, no test.

## coco (T 0.18)

| length | seed | mAP@R S1b / S2c / S2n | unique S1b / S2c / S2n | S_obj codon S1b / S2c / S2n | scene R codon S1b / S2c / S2n | colour-only lift slot 1 S2c / S2n | noun-only lift S2c / S2n |
|---|---|---|---|---|---|---|---|
| N39 | 42 | 0.6186 / 0.6116 / 0.6086 | 0.377 / 0.446 / 0.442 | +0.050 / -0.135 / +0.021 | -0.190 / -0.085 / +0.106 | 1.02 / 1.18 | 2.29 / 2.42 |
| N39 | 43 | 0.6290 / 0.6079 / 0.6088 | 0.385 / 0.437 / 0.450 | +0.088 / +0.201 / +0.018 | -0.088 / +0.060 / +0.022 | 0.65 / 2.05 | 2.57 / 2.25 |
| N39 | 44 | 0.6270 / 0.6135 / 0.6118 | 0.376 / 0.443 / 0.449 | -0.108 / +0.030 / +0.370 | +0.136 / -0.018 / -0.653 | 0.87 / 0.93 | 3.42 / 3.50 |

- N39: {"S2c": {"P_DELTA_obj": {"deltas": [-0.1852, 0.1134, 0.1383], "pass": false}, "P_SCENE": {"deltas": [0.1048, 0.148, -0.1545], "pass": false}, "P_RET": {"diff": -0.0139, "verdict": "user zone"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [-0.0287, -0.0696, 0.4783], "pass": false}, "P_SCENE": {"deltas": [0.2961, 0.1099, -0.7897], "pass": false}, "P_RET": {"diff": -0.0151, "verdict": "user zone"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [0.003, -0.0009, 0.0017], "dS_obj": [-0.1565, 0.183, -0.34], "dscene": [-0.1913, 0.0381, 0.6352], "dunique": [0.0042, -0.0132, -0.0061], "colour_driven_grouping_called": false, "mean_dmAP": 0.0013, "keep_colour_words": true}}

| N44 | 42 | 0.6368 / 0.6080 / 0.6145 | 0.387 / 0.450 / 0.463 | +0.092 / +0.034 / +0.295 | +0.045 / +0.169 / -0.473 | 1.26 / 0.75 | 3.08 / 2.06 |
| N44 | 43 | 0.6367 / 0.6000 / 0.5980 | 0.358 / 0.444 / 0.444 | +0.125 / +0.106 / +0.120 | +0.071 / +0.076 / -0.135 | 1.63 / 1.16 | 3.34 / 2.58 |
| N44 | 44 | 0.6272 / 0.5953 / 0.6050 | 0.378 / 0.423 / 0.454 | -0.003 / +0.149 / +0.097 | -0.188 / -0.613 / -0.297 | 1.12 / 0.66 | 2.64 / 2.50 |

- N44: {"S2c": {"P_DELTA_obj": {"deltas": [-0.0576, -0.0193, 0.1521], "pass": false}, "P_SCENE": {"deltas": [0.1245, 0.0052, -0.4248], "pass": false}, "P_RET": {"diff": -0.0325, "verdict": "stop"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [0.2027, -0.0055, 0.0999], "pass": false}, "P_SCENE": {"deltas": [-0.5179, -0.2059, -0.1097], "pass": false}, "P_RET": {"diff": -0.0278, "verdict": "user zone"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [-0.0065, 0.002, -0.0098], "dS_obj": [-0.2603, -0.0139, 0.0522], "dscene": [0.6424, 0.2111, -0.3151], "dunique": [-0.0127, -0.0006, -0.0304], "colour_driven_grouping_called": true, "mean_dmAP": -0.0048, "keep_colour_words": false}}

## nus (T 0.15)

| length | seed | mAP@R S1b / S2c / S2n | unique S1b / S2c / S2n | S_obj codon S1b / S2c / S2n | scene R codon S1b / S2c / S2n | colour-only lift slot 1 S2c / S2n | noun-only lift S2c / S2n |
|---|---|---|---|---|---|---|---|
| N4 | 42 | 0.7265 / 0.7314 / 0.7225 | 0.556 / 0.558 / 0.546 | -0.025 / +0.237 / +0.077 | +0.124 / -0.121 / +0.219 | 2.86 / 2.09 | 5.69 / 5.69 |
| N4 | 43 | 0.7355 / 0.7205 / 0.7276 | 0.544 / 0.552 / 0.542 | -0.108 / +0.175 / +0.372 | +0.163 / +0.170 / -0.123 | 2.58 / 2.40 | 6.19 / 7.57 |
| N4 | 44 | 0.7367 / 0.7091 / 0.7179 | 0.550 / 0.568 / 0.557 | +0.147 / +0.213 / +0.252 | -0.019 / +0.352 / +0.109 | 2.13 / 1.68 | 6.00 / 6.49 |

- N4: {"S2c": {"P_DELTA_obj": {"deltas": [0.2615, 0.2826, 0.0665], "pass": false}, "P_SCENE": {"deltas": [-0.2457, 0.0075, 0.371], "pass": false}, "P_RET": {"diff": -0.0126, "verdict": "user zone"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [0.1023, 0.48, 0.1047], "pass": false}, "P_SCENE": {"deltas": [0.0941, -0.286, 0.128], "pass": false}, "P_RET": {"diff": -0.0102, "verdict": "user zone"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [0.0089, -0.0071, -0.0088], "dS_obj": [0.1592, -0.1974, -0.0382], "dscene": [-0.3398, 0.2935, 0.243], "dunique": [0.0119, 0.0099, 0.0112], "colour_driven_grouping_called": true, "mean_dmAP": -0.0023, "keep_colour_words": false}}

| N9 | 42 | 0.7189 / 0.7192 / 0.7099 | 0.541 / 0.548 / 0.568 | +0.034 / -0.671 / +0.179 | +0.050 / +0.330 / +0.191 | 0.95 / 1.21 | 1.72 / 4.40 |
| N9 | 43 | 0.7202 / 0.7038 / 0.7223 | 0.543 / 0.561 / 0.557 | +0.168 / +0.305 / +0.364 | +0.192 / +0.091 / -0.146 | 1.40 / 1.19 | 4.47 / 4.51 |
| N9 | 44 | 0.7085 / 0.7153 / 0.7186 | 0.548 / 0.567 / 0.561 | -0.619 / +0.263 / +0.019 | +0.136 / +0.019 / +0.151 | 1.49 / 1.57 | 4.39 / 3.12 |

- N9: {"S2c": {"P_DELTA_obj": {"deltas": [-0.7047, 0.1373, 0.8816], "pass": false}, "P_SCENE": {"deltas": [0.2798, -0.101, -0.1169], "pass": false}, "P_RET": {"diff": -0.0031, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [0.1452, 0.1956, 0.6372], "pass": false}, "P_SCENE": {"deltas": [0.141, -0.3382, 0.0154], "pass": false}, "P_RET": {"diff": 0.001, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [0.0094, -0.0185, -0.0032], "dS_obj": [-0.8499, -0.0583, 0.2444], "dscene": [0.1388, 0.2372, -0.1323], "dunique": [-0.0204, 0.0038, 0.0062], "colour_driven_grouping_called": false, "mean_dmAP": -0.0041, "keep_colour_words": true}}

## flickr25k (T 0.1)

| length | seed | mAP@R S1b / S2c / S2n | unique S1b / S2c / S2n | S_obj codon S1b / S2c / S2n | scene R codon S1b / S2c / S2n | colour-only lift slot 1 S2c / S2n | noun-only lift S2c / S2n |
|---|---|---|---|---|---|---|---|
| N4 | 42 | 0.7614 / 0.7670 / 0.7650 | 0.518 / 0.534 / 0.528 | +0.045 / +0.298 / +0.138 | -0.159 / +0.128 / +0.185 | 2.30 / 3.44 | 6.14 / 4.97 |
| N4 | 43 | 0.7507 / 0.7620 / 0.7671 | 0.521 / 0.563 / 0.555 | +0.277 / +0.111 / +0.195 | -0.116 / +0.073 / -0.044 | 2.94 / 2.69 | 5.19 / 6.53 |
| N4 | 44 | 0.7402 / 0.7479 / 0.7459 | 0.560 / 0.588 / 0.566 | +0.428 / +0.253 / +0.348 | -0.177 / -0.043 / +0.177 | 2.70 / 2.72 | 4.20 / 5.38 |

- N4: {"S2c": {"P_DELTA_obj": {"deltas": [0.2528, -0.1661, -0.1749], "pass": false}, "P_SCENE": {"deltas": [0.287, 0.1891, 0.134], "pass": true}, "P_RET": {"diff": 0.0082, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [0.0928, -0.0822, -0.0799], "pass": false}, "P_SCENE": {"deltas": [0.344, 0.0719, 0.354], "pass": true}, "P_RET": {"diff": 0.0086, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [0.002, -0.0051, 0.002], "dS_obj": [0.16, -0.0839, -0.095], "dscene": [-0.057, 0.1172, -0.22], "dunique": [0.0069, 0.0078, 0.0213], "colour_driven_grouping_called": false, "mean_dmAP": -0.0004, "keep_colour_words": true}}

| N9 | 42 | 0.7363 / 0.7498 / 0.7435 | 0.623 / 0.633 / 0.666 | -0.025 / +0.301 / +0.447 | -0.069 / +0.149 / +0.195 | 2.89 / 2.30 | 5.91 / 6.87 |
| N9 | 43 | 0.7430 / 0.7531 / 0.7432 | 0.631 / 0.653 / 0.650 | +0.166 / +0.699 / -0.183 | -0.023 / -0.165 / +0.198 | 3.06 / 3.03 | 7.81 / 4.70 |
| N9 | 44 | 0.7378 / 0.7467 / 0.7414 | 0.647 / 0.666 / 0.659 | +0.313 / +0.369 / +0.255 | +0.286 / +0.227 / +0.181 | 2.44 / 2.56 | 7.29 / 8.69 |

- N9: {"S2c": {"P_DELTA_obj": {"deltas": [0.3261, 0.5333, 0.0564], "pass": false}, "P_SCENE": {"deltas": [0.2184, -0.1423, -0.0592], "pass": false}, "P_RET": {"diff": 0.0108, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "S2n": {"P_DELTA_obj": {"deltas": [0.472, -0.3488, -0.0581], "pass": false}, "P_SCENE": {"deltas": [0.2642, 0.2205, -0.1045], "pass": false}, "P_RET": {"diff": 0.0036, "verdict": "pass"}, "P_HEALTH": {"per_seed": [true, true, true], "pass": true}}, "colour_comparison": {"dmAP_S2c_minus_S2n": [0.0063, 0.0098, 0.0053], "dS_obj": [-0.1459, 0.8821, 0.1145], "dscene": [-0.0458, -0.3628, 0.0453], "dunique": [-0.0329, 0.0027, 0.0071], "colour_driven_grouping_called": false, "mean_dmAP": 0.0071, "keep_colour_words": true}}

