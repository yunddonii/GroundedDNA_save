# PDS — Plan Detach added to Pair BCE + Uncertainty (PPD) and to soft NT-Xent on CURRENT (SVPD visual path, STPD text-DNA path, SBPD both), vs CURRENT (seed 42 screen)

PPD = PCM1 + --routing_plan_detach_pool. SVPD = CURRENT + --routing_plan_detach_pool + --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1. STPD = CURRENT + --routing_plan_detach_pool + --text_hash_ntxent_target axis_soft --text_hash_ntxent_target_tau 0.1. SBPD = both soft targets with Plan Detach.
The soft visual target also replaces the dynamic temperature on the local slots. PD is the existing CURRENT + Plan Detach seed-42 run, scored here without training; it exists on NUS and Flickr only, so on COCO the soft target and Plan Detach cannot be separated.
Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0. PCM1 and PFK are their stored summaries.

## coco_T10W15

| reading | CURRENT | PCM1 | PFK | PPD | SVPD | STPD | SBPD |
|---|---|---|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5667 | 0.5770 | 0.5661 | 0.5877 | 0.6070 | 0.5890 |
| U/N BIOG | 0.4637 | 0.5679 | 0.6584 | 0.4939 | 0.5117 | 0.4209 | 0.5256 |
| U/N tuple | 0.5104 | 0.7947 | 0.9060 | 0.7304 | 0.6212 | 0.4760 | 0.6319 |
| pair | 1.466e-03 | 1.081e-03 | 4.576e-04 | 1.671e-03 | 1.067e-03 | 2.015e-03 | 1.105e-03 |
| S4 | 0.5936 | 0.4060 | 0.8801 | 0.3989 | 0.4925 | 0.4833 | 0.4103 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.448 / 3.973 / 1.978 / 5.526 | 6.634 / 4.048 / 6.545 / 6.413 | 4.230 / 3.651 / 3.597 / 5.301 | 4.616 / 4.004 / 2.871 / 6.068 | 5.839 / 3.212 / 3.622 / 5.541 | 5.240 / 4.285 / 2.257 / 6.387 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.495 / 0.575 / 0.435 / 0.555 | 0.541 / 0.634 / 0.491 / 0.598 | 0.484 / 0.598 / 0.470 / 0.556 | 0.526 / 0.640 / 0.570 / 0.591 | 0.561 / 0.657 / 0.564 / 0.584 | 0.548 / 0.628 / 0.556 / 0.624 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.080 / 0.028 / 0.017 / 0.187 | 0.095 / 0.036 / 0.018 / 0.194 | 0.066 / 0.031 / 0.016 / 0.184 | 0.071 / 0.028 / 0.022 / 0.133 | 0.077 / 0.025 / 0.029 / 0.137 | 0.069 / 0.038 / 0.029 / 0.143 |

**PPD vs CURRENT.** mAP -0.0599; U/N +0.0302; pair +14.0%; P(collision given no shared label) 9.936e-05 -> 2.788e-04 (+180.6%); largest bucket 105 -> 127; S4 -0.1947; own rel -31.3% / -27.5% / -3.0% / +2.2%; AP -0.0719 / -0.0604 / -0.1096 / -0.0276; near rel -13.3% / -14.2% / -51.0% / +37.6%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**SVPD vs CURRENT.** mAP -0.0383; U/N +0.0480; pair -27.3%; P(collision given no shared label) 9.936e-05 -> 7.493e-05 (-24.6%); largest bucket 105 -> 99; S4 -0.1011; own rel -25.0% / -20.5% / -22.6% / +17.0%; AP -0.0301 / -0.0182 / -0.0096 / +0.0073; near rel -6.7% / -20.4% / -32.0% / -0.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**STPD vs CURRENT.** mAP -0.0190; U/N -0.0428; pair +37.4%; P(collision given no shared label) 9.936e-05 -> 1.243e-04 (+25.1%); largest bucket 105 -> 129; S4 -0.1103; own rel -5.1% / -36.2% / -2.3% / +6.8%; AP +0.0053 / -0.0011 / -0.0159 / -0.0002; near rel +1.3% / -28.5% / -10.8% / +2.2%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**SBPD vs CURRENT.** mAP -0.0370; U/N +0.0619; pair -24.7%; P(collision given no shared label) 9.936e-05 -> 7.660e-05 (-22.9%); largest bucket 105 -> 93; S4 -0.1833; own rel -14.9% / -14.9% / -39.1% / +23.1%; AP -0.0080 / -0.0297 / -0.0232 / +0.0400; near rel -10.4% / +5.7% / -8.8% / +6.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PPD − PCM1 (adding Plan Detach to Pair BCE + Uncertainty).** mAP -0.0006; U/N -0.0740; pair +54.7%; S4 -0.0071; own rel -4.9% / -8.1% / +81.9% / -4.1%; AP -0.0110 / +0.0226 / +0.0349 / +0.0017.

**PPD − PFK (two whole settings: trainable keys and caption path with Plan Detach, against the frozen routing setting).** mAP -0.0109; U/N -0.1646; pair +265.2%; S4 -0.4812; own rel -36.2% / -9.8% / -45.0% / -17.3%; AP -0.0575 / -0.0369 / -0.0211 / -0.0422.

PPD last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.67, 0.42, 0.5204; local slot 2 0.71, 0.63, 0.5739; local action 0.29, 0.63, 0.3909; local scene 0.74, 0.19, 0.3650; text primary 0.69, 0.00, 0.1282; text slot 2 0.72, 0.00, 0.1298; text action 0.30, 0.00, 0.0598; text scene 0.76, 0.00, 0.0866. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.0507279634475708, 'old': 0.01533125527203083, 'ratio': 3.308793783187866}, 'local': {'new': 0.02433064766228199, 'old': 0.004393845330923796, 'ratio': 5.53743839263916}}.

## nus_base

| reading | CURRENT | PCM1 | PFK | PD | PPD | SVPD | STPD | SBPD |
|---|---|---|---|---|---|---|---|---|
| mAP@R | 0.6929 | 0.6943 | 0.6943 | 0.7012 | 0.6741 | 0.6729 | 0.6936 | 0.6735 |
| U/N BIOG | 0.5484 | 0.7314 | 0.7244 | 0.5086 | 0.6708 | 0.7022 | 0.4948 | 0.7170 |
| U/N tuple | 0.6213 | 0.9520 | 0.9562 | 0.5758 | 0.9233 | 0.8493 | 0.5680 | 0.8423 |
| pair | 1.335e-03 | 5.078e-04 | 4.256e-04 | 1.393e-03 | 7.621e-04 | 6.542e-04 | 1.456e-03 | 3.328e-04 |
| S4 | 0.7002 | 0.6557 | 1.1067 | 0.6759 | 0.8453 | 0.8963 | 0.5181 | 0.7349 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 3.851 / 2.817 / 4.892 / 4.020 | 8.876 / 4.197 / 6.695 / 5.685 | 6.558 / 3.148 / 7.340 / 5.634 | 4.771 / 3.596 / 6.586 / 5.245 | 7.010 / 3.542 / 6.280 / 6.791 | 5.574 / 2.950 / 5.430 / 4.527 | 7.037 / 3.727 / 3.097 / 6.286 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.340 / 0.735 / 0.577 / 0.492 | 0.428 / 0.798 / 0.605 / 0.527 | 0.432 / 0.737 / 0.647 / 0.524 | 0.357 / 0.768 / 0.578 / 0.509 | 0.433 / 0.777 / 0.633 / 0.534 | 0.436 / 0.730 / 0.630 / 0.509 | 0.433 / 0.793 / 0.622 / 0.542 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.039 / 0.244 / 0.025 / 0.118 | 0.033 / 0.317 / 0.046 / 0.108 | 0.059 / 0.220 / 0.030 / 0.129 | 0.046 / 0.227 / 0.025 / 0.110 | 0.047 / 0.285 / 0.027 / 0.122 | 0.052 / 0.236 / 0.053 / 0.129 | 0.057 / 0.289 / 0.040 / 0.119 |

**PPD vs CURRENT.** mAP -0.0187; U/N +0.1224; pair -42.9%; P(collision given no shared label) 1.993e-04 -> 2.774e-04 (+39.2%); largest bucket 212 -> 161; S4 +0.1451; own rel -26.0% / +8.7% / -17.5% / +3.4%; AP -0.0679 / +0.0204 / -0.0652 / -0.0045; near rel -10.1% / -9.6% / -6.3% / -24.5%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SVPD vs CURRENT.** mAP -0.0200; U/N +0.1539; pair -51.0%; P(collision given no shared label) 1.993e-04 -> 8.368e-05 (-58.0%); largest bucket 212 -> 176; S4 +0.1961; own rel +8.8% / +7.1% / -21.3% / +33.9%; AP +0.0077 / +0.0298 / -0.0096 / +0.0204; near rel -7.5% / +13.6% / +3.2% / -15.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**STPD vs CURRENT.** mAP +0.0008; U/N -0.0535; pair +9.0%; P(collision given no shared label) 1.993e-04 -> 3.087e-04 (+54.9%); largest bucket 212 -> 101; S4 -0.1821; own rel -13.5% / -10.8% / -31.9% / -10.8%; AP +0.0109 / -0.0172 / -0.0131 / -0.0047; near rel +2.2% / -5.8% / +98.3% / -11.0%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**SBPD vs CURRENT.** mAP -0.0194; U/N +0.1687; pair -75.1%; P(collision given no shared label) 1.993e-04 -> 5.448e-05 (-72.7%); largest bucket 212 -> 56; S4 +0.0347; own rel +9.2% / +12.7% / -61.2% / +23.9%; AP +0.0076 / +0.0456 / -0.0210 / +0.0289; near rel +12.5% / +15.1% / +52.3% / -18.2%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PPD − PCM1 (adding Plan Detach to Pair BCE + Uncertainty).** mAP -0.0202; U/N -0.0606; pair +50.1%; S4 +0.1896; own rel +23.9% / +27.7% / +34.6% / +30.5%; AP +0.0171 / +0.0333 / +0.0008 / +0.0169.

**PPD − PFK (two whole settings: trainable keys and caption path with Plan Detach, against the frozen routing setting).** mAP -0.0202; U/N -0.0537; pair +79.1%; S4 -0.2614; own rel -46.2% / -14.3% / -1.6% / -7.7%; AP -0.0711 / -0.0296 / -0.0269 / -0.0186.

**SVPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0283; U/N +0.1937; pair -53.0%; S4 +0.2204; own rel +6.9% / +12.5% / -14.4% / +20.5%; AP +0.0006 / +0.0401 / -0.0140 / +0.0097.

**STPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0076; U/N -0.0138; pair +4.5%; S4 -0.1578; own rel -15.0% / -6.3% / -26.0% / -19.6%; AP +0.0039 / -0.0070 / -0.0174 / -0.0153.

**SBPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0277; U/N +0.2085; pair -76.1%; S4 +0.0590; own rel +7.3% / +18.4% / -57.8% / +11.6%; AP +0.0006 / +0.0558 / -0.0253 / +0.0182.

**PD vs CURRENT (read-only comparator).** mAP +0.0083; U/N -0.0398; pair +4.4%; S4 -0.0243.

PPD last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.55, 0.4185; local slot 2 0.79, 0.13, 0.3397; local action 0.37, 0.59, 0.4106; local scene 0.75, 0.14, 0.2682; text primary 0.72, 0.00, 0.1102; text slot 2 0.81, 0.00, 0.0380; text action 0.39, 0.00, 0.0713; text scene 0.77, 0.00, 0.0613. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.060271769762039185, 'old': 0.014831720851361752, 'ratio': 4.06370735168457}, 'local': {'new': 0.03238280117511749, 'old': 0.004524481017142534, 'ratio': 7.157240867614746}}.

## flickr25k_base

| reading | CURRENT | PCM1 | PFK | PD | PPD | SVPD | STPD | SBPD |
|---|---|---|---|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7657 | 0.7608 | 0.7482 | 0.7628 | 0.7442 | 0.7444 | 0.7179 |
| U/N BIOG | 0.5364 | 0.6384 | 0.7227 | 0.5620 | 0.5904 | 0.6556 | 0.5476 | 0.6776 |
| U/N tuple | 0.6333 | 0.9247 | 0.9509 | 0.6449 | 0.9478 | 0.8027 | 0.6418 | 0.8144 |
| pair | 1.959e-03 | 1.015e-03 | 5.409e-04 | 1.920e-03 | 8.269e-04 | 7.902e-04 | 2.205e-03 | 8.122e-04 |
| S4 | 0.4470 | 0.3793 | 0.8073 | 0.3474 | 0.4175 | 0.3842 | 0.4201 | 0.3342 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.937 / 2.267 / 2.715 / 1.974 | 5.887 / 3.120 / 3.314 / 4.124 | 4.720 / 2.285 / 4.769 / 3.316 | 6.006 / 2.492 / 1.907 / 1.949 | 4.906 / 2.902 / 2.757 / 2.608 | 5.400 / 2.360 / 5.050 / 3.195 | 4.736 / 3.105 / 3.400 / 1.627 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.352 / 0.701 / 0.472 / 0.460 | 0.424 / 0.741 / 0.479 / 0.520 | 0.414 / 0.676 / 0.533 / 0.527 | 0.336 / 0.689 / 0.468 / 0.480 | 0.367 / 0.730 / 0.524 / 0.537 | 0.390 / 0.675 / 0.540 / 0.509 | 0.405 / 0.726 / 0.526 / 0.540 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.050 / 0.151 / 0.025 / 0.054 | 0.061 / 0.159 / 0.025 / 0.052 | 0.057 / 0.146 / 0.027 / 0.072 | 0.042 / 0.142 / 0.023 / 0.066 | 0.062 / 0.168 / 0.020 / 0.081 | 0.053 / 0.138 / 0.027 / 0.072 | 0.050 / 0.128 / 0.022 / 0.063 |

**PPD vs CURRENT.** mAP +0.0204; U/N +0.0540; pair -57.8%; P(collision given no shared label) 1.503e-04 -> 1.423e-04 (-5.3%); largest bucket 72 -> 40; S4 -0.0295; own rel +1.0% / +10.4% / -58.0% / -44.5%; AP -0.0722 / +0.0094 / -0.0667 / -0.0629; near rel -20.6% / +11.1% / -26.7% / +8.6%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SVPD vs CURRENT.** mAP +0.0018; U/N +0.1191; pair -59.7%; P(collision given no shared label) 1.503e-04 -> 4.888e-05 (-67.5%); largest bucket 72 -> 40; S4 -0.0628; own rel -17.5% / +28.6% / -39.2% / -25.8%; AP -0.0411 / +0.0500 / -0.0109 / -0.0054; near rel +17.4% / +31.7% / -33.9% / +31.8%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**STPD vs CURRENT.** mAP +0.0020; U/N +0.0111; pair +12.6%; P(collision given no shared label) 1.503e-04 -> 2.134e-04 (+42.0%); largest bucket 72 -> 124; S4 -0.0269; own rel -9.2% / +4.6% / +11.3% / -9.1%; AP -0.0185 / -0.0046 / +0.0057 / -0.0338; near rel +1.4% / +7.7% / -11.1% / +17.0%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**SBPD vs CURRENT.** mAP -0.0246; U/N +0.1411; pair -58.5%; P(collision given no shared label) 1.503e-04 -> 7.256e-05 (-51.7%); largest bucket 72 -> 71; S4 -0.1128; own rel -20.3% / +37.6% / -25.1% / -53.7%; AP -0.0033 / +0.0462 / -0.0089 / -0.0027; near rel -4.4% / -0.1% / -27.8% / +3.3%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PPD − PCM1 (adding Plan Detach to Pair BCE + Uncertainty).** mAP -0.0028; U/N -0.0480; pair -18.6%; S4 +0.0382; own rel +21.7% / +9.9% / -29.8% / -1.3%; AP -0.0155 / -0.0111 / -0.0045 / +0.0200.

**PPD − PFK (two whole settings: trainable keys and caption path with Plan Detach, against the frozen routing setting).** mAP +0.0020; U/N -0.1322; pair +52.9%; S4 -0.3898; own rel +2.0% / -20.1% / -42.5% / -52.7%; AP -0.0875 / -0.0516 / -0.0112 / -0.0396.

**SVPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0040; U/N +0.0936; pair -58.8%; S4 +0.0368; own rel +3.9% / +27.0% / -42.2% / -21.4%; AP -0.0467 / +0.0535 / -0.0092 / +0.0107.

**STPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0038; U/N -0.0144; pair +14.8%; S4 +0.0727; own rel +14.4% / +3.3% / +5.9% / -3.6%; AP -0.0241 / -0.0010 / +0.0073 / -0.0177.

**SBPD − PD (adding this soft target on top of the existing CURRENT + Plan Detach).** mAP -0.0304; U/N +0.1156; pair -57.7%; S4 -0.0132; own rel +0.3% / +35.9% / -28.7% / -50.9%; AP -0.0089 / +0.0498 / -0.0073 / +0.0134.

**PD vs CURRENT (read-only comparator).** mAP +0.0057; U/N +0.0256; pair -2.0%; S4 -0.0996.

PPD last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.54, 0.5377; local slot 2 0.63, 0.29, 0.2537; local action 0.38, 0.60, 0.0338; local scene 0.34, 0.46, 0.2928; text primary 0.72, 0.00, 0.0234; text slot 2 0.65, 0.00, 0.0069; text action 0.39, 0.00, 0.0166; text scene 0.35, 0.00, 0.0047. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06905615329742432, 'old': 0.01497555896639824, 'ratio': 4.611257076263428}, 'local': {'new': 0.032884445041418076, 'old': 0.004715407732874155, 'ratio': 6.973828315734863}}.

Seed-42 screen: PPD 0 / 3 pass, advance-eligible 0 / 3; SVPD 0 / 3 pass, advance-eligible 0 / 3; STPD 0 / 3 pass, advance-eligible 0 / 3; SBPD 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses, soft labels in general, or other soft-target temperatures. A pass does not isolate a cause: PPD changes input, relation, local second-view term, loss form and the plan's gradient together; a soft arm changes the target, the local dynamic temperature and the plan's gradient together. The differences are one seed, not interaction tests. The caption relation shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Nothing starts automatically from this result.
