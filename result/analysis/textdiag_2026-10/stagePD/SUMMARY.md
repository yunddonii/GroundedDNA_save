# Stage PD: caption-free student router + transport-plan distillation (PD1 one stage; PD2 frozen from epoch 20); COCO N39

Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary object axes; gdiff = pairs whose global codewords differ; label lift = COCO-category slot-1 lift (evaluation only); D7c = slot-1 deployed routing mass on the named COCO object / chance. All rows re-scored on this tree. Descriptive, n = 3 seeds, no test.

| arm | seed | mAP@R | unique | dead | S_obj (gdiff) | R primary [95 % CI] | R primary no-person / person-only | R secondary | codon S | label lift 1 | agree / deployed cw S | D7c slot 1 | slot cos | plan agree (end stage 1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S2c base | 42 | 0.6116 | 0.446 | 0.041 | -0.135 (-0.099) | -0.473 [-0.65, -0.31] | -0.951 / -0.006 | +0.203 | +0.033 | 1.69 | 0.445 / -0.046 | 1.11 | 0.679 | — |
| S2c base | 43 | 0.6079 | 0.437 | 0.042 | +0.201 (+0.261) | +0.264 [+0.15, +0.37] | +0.279 / +0.222 | +0.138 | +0.103 | 2.11 | 0.439 / +0.014 | 1.16 | 0.685 | — |
| S2c base | 44 | 0.6135 | 0.443 | 0.031 | +0.030 (+0.058) | +0.148 [+0.03, +0.27] | +0.323 / -0.170 | -0.088 | +0.007 | 2.17 | 0.444 / +0.051 | 1.08 | 0.722 | — |
| S2cK1d0 (ref) | 42 | 0.6196 | 0.467 | 0.005 | +0.271 (+0.378) | +0.749 [+0.66, +0.85] | +0.765 / +0.685 | -0.206 | +0.254 | 2.43 | 0.562 / +0.142 | 1.78 | 0.737 | — |
| S2cK1d0 (ref) | 43 | 0.6109 | 0.433 | 0.005 | +0.391 (+0.479) | +0.671 [+0.56, +0.79] | +0.731 / +0.512 | +0.112 | +0.200 | 2.30 | 0.569 / +0.090 | 1.84 | 0.775 | — |
| S2cK1d0 (ref) | 44 | 0.5990 | 0.440 | 0.006 | +0.438 (+0.518) | +0.772 [+0.65, +0.90] | +0.770 / +0.744 | +0.104 | +0.204 | 2.32 | 0.553 / +0.103 | 1.89 | 0.764 | — |
| S2cPD1 | 42 | 0.6277 | 0.435 | 0.000 | +0.307 (+0.374) | +0.529 [+0.41, +0.64] | +0.595 / +0.339 | +0.086 | +0.199 | 2.42 | 0.599 / +0.143 | 1.91 | 0.775 | 0.524 |
| S2cPD1 | 43 | 0.6209 | 0.440 | 0.000 | +0.374 (+0.450) | +0.643 [+0.55, +0.76] | +0.713 / +0.437 | +0.105 | +0.274 | 2.42 | 0.609 / +0.145 | 1.89 | 0.793 | 0.516 |
| S2cPD1 | 44 | 0.6197 | 0.450 | 0.000 | +0.266 (+0.348) | +0.539 [+0.43, +0.65] | +0.590 / +0.422 | -0.008 | +0.214 | 2.23 | 0.597 / +0.126 | 1.69 | 0.787 | 0.519 |
| S2cPD2 | 42 | 0.6315 | 0.350 | 0.000 | +0.285 (+0.372) | +0.565 [+0.48, +0.69] | +0.553 / +0.571 | +0.006 | +0.203 | 2.35 | 0.787 / +0.117 | 1.76 | 0.904 | 0.572 |
| S2cPD2 | 43 | 0.6361 | 0.352 | 0.000 | +0.290 (+0.354) | +0.458 [+0.37, +0.54] | +0.417 / +0.506 | +0.121 | +0.240 | 2.49 | 0.775 / +0.163 | 1.73 | 0.914 | 0.563 |
| S2cPD2 | 44 | 0.6316 | 0.351 | 0.000 | +0.223 (+0.287) | +0.313 [+0.21, +0.43] | +0.204 / +0.489 | +0.133 | +0.206 | 2.33 | 0.783 / +0.123 | 1.66 | 0.912 | 0.568 |

- S2cPD1 vs S2c base: {"dS_obj": [0.4426, 0.1732, 0.2354], "mean_dS_obj": 0.2837, "P_DELTA_obj_3of3": false, "pooled_secondary": true, "dR_primary": [1.0023, 0.3791, 0.3911], "object_axis_secondary": true, "dS_obj_gdiff": [0.4732, 0.1887, 0.2908], "P_ROBUST_sign_3of3": true, "dmAP": 0.0118, "P_RET": "pass", "P_HEALTH": true, "dunique": [-0.012, 0.004, 0.007], "verdict_role": "pre-registered verdict"}
- S2cPD2 vs S2c base: {"dS_obj": [0.4206, 0.0884, 0.1932], "mean_dS_obj": 0.2341, "P_DELTA_obj_3of3": false, "pooled_secondary": true, "dR_primary": [1.0375, 0.1938, 0.1654], "object_axis_secondary": true, "dS_obj_gdiff": [0.4715, 0.0934, 0.2297], "P_ROBUST_sign_3of3": true, "dmAP": 0.0221, "P_RET": "pass", "P_HEALTH": false, "dunique": [-0.096, -0.085, -0.092], "verdict_role": "pre-registered verdict"}
- S2cPD2 vs S2cPD1: {"dS_obj": [-0.022, -0.0848, -0.0422], "mean_dS_obj": -0.0497, "P_DELTA_obj_3of3": false, "pooled_secondary": false, "dR_primary": [0.0352, -0.1853, -0.2257], "object_axis_secondary": false, "dS_obj_gdiff": [-0.0017, -0.0953, -0.0611], "P_ROBUST_sign_3of3": false, "dmAP": 0.0103, "P_RET": "pass", "P_HEALTH": false, "dunique": [-0.085, -0.088, -0.099], "verdict_role": "stage-2 effect (descriptive)"}
- S2cK1d0 (ref) vs S2c base: {"dS_obj": [0.4067, 0.1901, 0.408], "mean_dS_obj": 0.3349, "P_DELTA_obj_3of3": true, "pooled_secondary": true, "dR_primary": [1.2222, 0.4065, 0.6239], "object_axis_secondary": true, "dS_obj_gdiff": [0.4777, 0.2177, 0.4606], "P_ROBUST_sign_3of3": true, "dmAP": -0.0012, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.021, -0.004, -0.003], "verdict_role": "reference (no verdict)"}
