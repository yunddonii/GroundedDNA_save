# Stage T1/T2 summary: stronger / whitened-space dynamic temperature (T1a, T1b) and the dynamic-τ contrastive on the deployment path (T2a, T2b), S2c base, COCO N39

Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary; gdiff = pairs whose global codewords differ; label lift = COCO-category slot-1 lift (evaluation only). Descriptive, n = 3 seeds, no test.

| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | label lift slot 1 | agree / deployed codeword S | slot cos | cibhash loss |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 42 | 0.6116 | 0.446 | 0.041 | -0.135 (-0.099) | +0.033 | 1.69 | 0.445 / -0.046 | 0.679 | 2.4032 |
| base | 43 | 0.6079 | 0.437 | 0.042 | +0.201 (+0.261) | +0.103 | 2.11 | 0.439 / +0.014 | 0.685 | 2.4040 |
| base | 44 | 0.6135 | 0.443 | 0.031 | +0.030 (+0.058) | +0.007 | 2.17 | 0.444 / +0.051 | 0.722 | 2.4026 |
| K1d (ref) | 42 | 0.6120 | 0.459 | 0.009 | +0.377 (+0.471) | +0.153 | 2.41 | 0.556 / +0.069 | 0.728 | 2.3980 |
| K1d (ref) | 43 | 0.6063 | 0.444 | 0.011 | +0.233 (+0.291) | +0.213 | 2.19 | 0.537 / +0.093 | 0.736 | 2.4017 |
| K1d (ref) | 44 | 0.6137 | 0.440 | 0.013 | +0.318 (+0.443) | +0.249 | 2.49 | 0.543 / +0.158 | 0.764 | 2.4002 |
| T1a | 42 | 0.6160 | 0.426 | 0.066 | -0.002 (+0.016) | -0.018 | 1.98 | 0.318 / -0.032 | 0.675 | 2.9700 |
| T1a | 43 | 0.6108 | 0.452 | 0.067 | -0.111 (-0.107) | +0.005 | 1.91 | 0.317 / -0.028 | 0.660 | 2.9712 |
| T1a | 44 | 0.6031 | 0.454 | 0.067 | +0.104 (+0.148) | +0.049 | 2.10 | 0.324 / -0.028 | 0.656 | 2.9704 |
| T1b | 42 | 0.6282 | 0.441 | 0.020 | +0.156 (+0.213) | +0.083 | 2.09 | 0.445 / +0.002 | 0.739 | 3.0021 |
| T1b | 43 | 0.6108 | 0.436 | 0.023 | +0.137 (+0.183) | +0.050 | 2.15 | 0.466 / +0.046 | 0.731 | 3.0041 |
| T1b | 44 | 0.6016 | 0.433 | 0.023 | +0.147 (+0.140) | +0.052 | 1.99 | 0.449 / -0.103 | 0.699 | 3.0027 |
| T2a | 42 | 0.6131 | 0.422 | 0.006 | -0.053 (-0.027) | +0.092 | 1.86 | 0.519 / +0.079 | 0.908 | 2.4083 |
| T2a | 43 | 0.6250 | 0.402 | 0.005 | +0.182 (+0.164) | +0.074 | 2.18 | 0.532 / +0.022 | 0.902 | 2.4097 |
| T2a | 44 | 0.6036 | 0.423 | 0.011 | -0.039 (+0.003) | +0.047 | 1.52 | 0.484 / -0.072 | 0.895 | 2.4102 |
| T2b | 42 | 0.6205 | 0.410 | 0.005 | +0.084 (+0.105) | +0.086 | 2.05 | 0.554 / -0.043 | 0.925 | 3.0078 |
| T2b | 43 | 0.6252 | 0.416 | 0.005 | +0.147 (+0.186) | +0.076 | 2.07 | 0.540 / -0.060 | 0.908 | 3.0090 |
| T2b | 44 | 0.6144 | 0.436 | 0.005 | +0.137 (+0.188) | +0.061 | 2.17 | 0.536 / +0.009 | 0.915 | 3.0070 |

- K1d (ref) vs base: {"dS_obj": [0.512, 0.0319, 0.2882], "P_DELTA_obj_3of3": false, "pooled_secondary_mean_ge_T_and_2of3_positive": true, "mean_dS_obj": 0.2774, "dS_obj_gdiff": [0.5705, 0.0297, 0.3853], "P_ROBUST_sign_3of3": true, "dmAP": -0.0003, "P_RET": "pass", "P_HEALTH": true, "dunique": [0.013, 0.007, -0.003]}
- T1a vs base: {"dS_obj": [0.1334, -0.3124, 0.074], "P_DELTA_obj_3of3": false, "pooled_secondary_mean_ge_T_and_2of3_positive": false, "mean_dS_obj": -0.035, "dS_obj_gdiff": [0.1152, -0.3676, 0.0906], "P_ROBUST_sign_3of3": false, "dmAP": -0.001, "P_RET": "pass", "P_HEALTH": true, "dunique": [-0.021, 0.015, 0.011]}
- T1b vs base: {"dS_obj": [0.2914, -0.0645, 0.117], "P_DELTA_obj_3of3": false, "pooled_secondary_mean_ge_T_and_2of3_positive": false, "mean_dS_obj": 0.1146, "dS_obj_gdiff": [0.312, -0.0785, 0.0825], "P_ROBUST_sign_3of3": false, "dmAP": 0.0025, "P_RET": "pass", "P_HEALTH": true, "dunique": [-0.005, -0.001, -0.01]}
- T2a vs base: {"dS_obj": [0.0823, -0.0192, -0.0695], "P_DELTA_obj_3of3": false, "pooled_secondary_mean_ge_T_and_2of3_positive": false, "mean_dS_obj": -0.0021, "dS_obj_gdiff": [0.0723, -0.0973, -0.0548], "P_ROBUST_sign_3of3": false, "dmAP": 0.0029, "P_RET": "pass", "P_HEALTH": true, "dunique": [-0.024, -0.035, -0.021]}
- T2b vs base: {"dS_obj": [0.2193, -0.0545, 0.1073], "P_DELTA_obj_3of3": false, "pooled_secondary_mean_ge_T_and_2of3_positive": false, "mean_dS_obj": 0.0907, "dS_obj_gdiff": [0.2048, -0.0753, 0.1301], "P_ROBUST_sign_3of3": false, "dmAP": 0.009, "P_RET": "pass", "P_HEALTH": true, "dunique": [-0.037, -0.021, -0.007]}
