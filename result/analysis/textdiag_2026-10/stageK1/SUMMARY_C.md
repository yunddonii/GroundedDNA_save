# Stage K1′ addendum 2: K1d without sharing (K1d0), K1d on dense keys+values with v3 captions (K1dDV), K1d + whitened strong temperature (K1dT1b), K1d on colour-stripped captions (S2nK1d); COCO N39

Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary; gdiff = pairs whose global codewords differ; label lift = COCO-category slot-1 lift (evaluation only). Descriptive, n = 3 seeds, no test.

| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | label lift slot 1 | agree / deployed codeword S | slot cos |
|---|---|---|---|---|---|---|---|---|---|
| S2c base | 42 | 0.6116 | 0.446 | 0.041 | -0.135 (-0.099) | +0.033 | 1.69 | 0.445 / -0.046 | 0.679 |
| S2c base | 43 | 0.6079 | 0.437 | 0.042 | +0.201 (+0.261) | +0.103 | 2.11 | 0.439 / +0.014 | 0.685 |
| S2c base | 44 | 0.6135 | 0.443 | 0.031 | +0.030 (+0.058) | +0.007 | 2.17 | 0.444 / +0.051 | 0.722 |
| S2n base | 42 | 0.6086 | 0.442 | 0.017 | +0.021 (+0.056) | +0.048 | 1.97 | 0.417 / -0.024 | 0.720 |
| S2n base | 43 | 0.6088 | 0.450 | 0.028 | +0.018 (+0.041) | +0.061 | 2.15 | 0.426 / -0.031 | 0.704 |
| S2n base | 44 | 0.6118 | 0.449 | 0.048 | +0.370 (+0.424) | +0.060 | 2.18 | 0.400 / +0.054 | 0.676 |
| S2cK1d (ref) | 42 | 0.6120 | 0.459 | 0.009 | +0.377 (+0.471) | +0.153 | 2.41 | 0.556 / +0.069 | 0.728 |
| S2cK1d (ref) | 43 | 0.6063 | 0.444 | 0.011 | +0.233 (+0.291) | +0.213 | 2.19 | 0.537 / +0.093 | 0.736 |
| S2cK1d (ref) | 44 | 0.6137 | 0.440 | 0.013 | +0.318 (+0.443) | +0.249 | 2.49 | 0.543 / +0.158 | 0.764 |
| S2cK1d0 | 42 | 0.6196 | 0.467 | 0.005 | +0.271 (+0.378) | +0.254 | 2.43 | 0.562 / +0.142 | 0.737 |
| S2cK1d0 | 43 | 0.6109 | 0.433 | 0.005 | +0.391 (+0.479) | +0.200 | 2.30 | 0.569 / +0.090 | 0.775 |
| S2cK1d0 | 44 | 0.5990 | 0.440 | 0.006 | +0.438 (+0.518) | +0.204 | 2.32 | 0.553 / +0.103 | 0.764 |
| S2cK1dDV | 42 | 0.6034 | 0.494 | 0.000 | +0.200 (+0.265) | +0.165 | 2.00 | 0.617 / +0.075 | 0.841 |
| S2cK1dDV | 43 | 0.6138 | 0.488 | 0.000 | +0.112 (+0.128) | +0.173 | 2.17 | 0.623 / +0.035 | 0.852 |
| S2cK1dDV | 44 | 0.6171 | 0.514 | 0.000 | +0.155 (+0.207) | +0.189 | 2.22 | 0.627 / +0.006 | 0.838 |
| S2cK1dT1b | 42 | 0.6118 | 0.462 | 0.006 | +0.158 (+0.228) | +0.180 | 2.04 | 0.552 / +0.092 | 0.760 |
| S2cK1dT1b | 43 | 0.6169 | 0.466 | 0.006 | +0.286 (+0.325) | +0.143 | 2.15 | 0.534 / +0.058 | 0.742 |
| S2cK1dT1b | 44 | 0.6052 | 0.476 | 0.011 | +0.123 (+0.126) | +0.046 | 2.19 | 0.564 / +0.009 | 0.771 |
| S2nK1d | 42 | 0.6150 | 0.456 | 0.023 | +0.121 (+0.203) | +0.198 | 2.32 | 0.543 / +0.075 | 0.732 |
| S2nK1d | 43 | 0.6196 | 0.460 | 0.013 | +0.253 (+0.307) | +0.228 | 2.31 | 0.542 / +0.076 | 0.760 |
| S2nK1d | 44 | 0.6048 | 0.467 | 0.017 | +0.325 (+0.388) | +0.167 | 2.10 | 0.511 / +0.118 | 0.730 |

- S2cK1d0 vs S2c base: {"vs": "S2c base", "dS_obj": [0.4067, 0.1901, 0.408], "mean_dS_obj": 0.3349, "P_DELTA_obj_3of3": true, "pooled_secondary": true, "dS_obj_gdiff": [0.4777, 0.2177, 0.4606], "P_ROBUST_sign_3of3": true, "dmAP": -0.0012, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.021, -0.004, -0.003]}
- S2cK1dDV vs S2c base: {"vs": "S2c base", "dS_obj": [0.3351, -0.0894, 0.1251], "mean_dS_obj": 0.1236, "P_DELTA_obj_3of3": false, "pooled_secondary": false, "dS_obj_gdiff": [0.3646, -0.1328, 0.1491], "P_ROBUST_sign_3of3": false, "dmAP": 0.0004, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.048, 0.052, 0.071]}
- S2cK1dT1b vs S2c base: {"vs": "S2c base", "dS_obj": [0.2928, 0.0843, 0.093], "mean_dS_obj": 0.1567, "P_DELTA_obj_3of3": false, "pooled_secondary": false, "dS_obj_gdiff": [0.3278, 0.064, 0.0679], "P_ROBUST_sign_3of3": true, "dmAP": 0.0003, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.016, 0.03, 0.033]}
- S2nK1d vs S2n base: {"vs": "S2n base", "dS_obj": [0.1001, 0.2353, -0.0449], "mean_dS_obj": 0.0968, "P_DELTA_obj_3of3": false, "pooled_secondary": false, "dS_obj_gdiff": [0.1472, 0.2662, -0.0353], "P_ROBUST_sign_3of3": false, "dmAP": 0.0034, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.014, 0.01, 0.018]}
- S2cK1d (ref) vs S2c base: {"vs": "S2c base", "dS_obj": [0.512, 0.0319, 0.2882], "mean_dS_obj": 0.2774, "P_DELTA_obj_3of3": false, "pooled_secondary": true, "dS_obj_gdiff": [0.5705, 0.0297, 0.3853], "P_ROBUST_sign_3of3": true, "dmAP": -0.0003, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.013, 0.007, -0.003]}
