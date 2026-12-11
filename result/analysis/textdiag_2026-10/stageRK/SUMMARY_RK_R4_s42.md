# Router screen R4 — K8 cluster UOT + the CURRENT adaptive top-p (no training, seed 42)

R4 = R3 (per-image spherical k-means K = 8 on the routing keys, the same UOT with membership-count mass) + the CURRENT confidence-adaptive
top-p on the cluster plan rows (actual row mass, same signal / min / max / keep rule / row-mass restoration), lifted to patches. R3 and R4
differ only by the mask. The cluster UOT is not an exact reduction of the patch UOT (lifting adds -sum Q log n_c to the entropy), so this is a
cluster-unit comparison. Same validation protocol and scorers as R0-R3. Descriptive; one seed; no test.

## coco_T10W15

| reading | R0 | R3 | R4 | R4 - R0 | R4 - R3 |
|---|---|---|---|---|---|
| val mAP@R (BIOG) | 0.6260 | 0.6232 | 0.6205 | -0.0055 | -0.0027 |
| U/N (BIOG) | 0.464 | 0.440 | 0.481 | +0.018 | +0.041 |
| tuple U_K/N | 0.510 | 0.483 | 0.528 | +0.018 | +0.045 |
| S4 | 0.594 | 0.541 | 0.601 | +0.007 | +0.059 |
| pair collision (BIOG) | 1.47e-03 | 1.64e-03 | 1.34e-03 | -1.26e-04 | -3.05e-04 |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 | 4.948 / 4.696 / 4.262 / 4.588 | 6.185 / 4.978 / 3.898 / 4.949 | +0.029 / -0.057 / +0.190 / -0.238 | +1.237 / +0.282 / -0.364 / +0.361 |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 | 0.542 / 0.653 / 0.577 / 0.571 | 0.553 / 0.659 / 0.571 / 0.578 | -0.003 / +0.001 / -0.009 / -0.006 | +0.010 / +0.006 / -0.006 / +0.007 |
| P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 | 0.078 / 0.038 / 0.033 / 0.131 | 0.076 / 0.035 / 0.033 / 0.132 | -0.001 / -0.000 / +0.001 / -0.001 | -0.002 / -0.003 / -0.001 / +0.001 |
| own lift rel. R4 vs R0 | | | | +0% / -1% / +5% / -5% | |
| validity / length (R4) | | | 1.0 / 15 | | |
| R4 controls: mask on N-patch premask vs CURRENT / lift-order / UOT premask (max abs diff) | | | 0.0e+00 / 1.4e-09 / 1.0e-08 | | |
| R4 plan argmax == R0 (patches) | | | 0.681 | | |

## nus_base

| reading | R0 | R3 | R4 | R4 - R0 | R4 - R3 |
|---|---|---|---|---|---|
| val mAP@R (BIOG) | 0.6929 | 0.6865 | 0.6904 | -0.0025 | +0.0039 |
| U/N (BIOG) | 0.548 | 0.495 | 0.584 | +0.036 | +0.089 |
| tuple U_K/N | 0.621 | 0.564 | 0.653 | +0.031 | +0.088 |
| S4 | 0.700 | 0.567 | 0.703 | +0.003 | +0.136 |
| pair collision (BIOG) | 1.33e-03 | 1.66e-03 | 1.19e-03 | -1.49e-04 | -4.78e-04 |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 | 5.053 / 2.841 / 7.652 / 4.487 | 6.478 / 3.128 / 8.619 / 5.218 | +0.034 / -0.180 / +0.640 / +0.145 | +1.425 / +0.287 / +0.967 / +0.731 |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 | 0.410 / 0.725 / 0.639 / 0.494 | 0.418 / 0.730 / 0.640 / 0.513 | -0.007 / -0.018 / -0.003 / -0.000 | +0.008 / +0.005 / +0.001 / +0.018 |
| P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 | 0.048 / 0.233 / 0.025 / 0.137 | 0.049 / 0.232 / 0.027 / 0.142 | -0.001 / -0.019 / +0.000 / -0.003 | +0.001 / -0.001 / +0.001 / +0.005 |
| own lift rel. R4 vs R0 | | | | +1% / -5% / +8% / +3% | |
| validity / length (R4) | | | 1.0 / 15 | | |
| R4 controls: mask on N-patch premask vs CURRENT / lift-order / UOT premask (max abs diff) | | | 0.0e+00 / 1.4e-09 / 1.1e-08 | | |
| R4 plan argmax == R0 (patches) | | | 0.725 | | |

## flickr25k_base

| reading | R0 | R3 | R4 | R4 - R0 | R4 - R3 |
|---|---|---|---|---|---|
| val mAP@R (BIOG) | 0.7425 | 0.7407 | 0.7417 | -0.0008 | +0.0011 |
| U/N (BIOG) | 0.536 | 0.500 | 0.554 | +0.017 | +0.053 |
| tuple U_K/N | 0.633 | 0.592 | 0.648 | +0.015 | +0.056 |
| S4 | 0.447 | 0.389 | 0.449 | +0.002 | +0.059 |
| pair collision (BIOG) | 1.96e-03 | 2.41e-03 | 1.80e-03 | -1.62e-04 | -6.11e-04 |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 | 5.617 / 2.169 / 4.488 / 3.290 | 5.889 / 2.232 / 4.551 / 3.491 | -0.055 / -0.025 / +0.014 / -0.023 | +0.272 / +0.063 / +0.063 / +0.201 |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 | 0.417 / 0.675 / 0.524 / 0.537 | 0.414 / 0.680 / 0.523 / 0.541 | +0.006 / +0.000 / -0.012 / -0.001 | -0.003 / +0.005 / -0.002 / +0.005 |
| P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 | 0.052 / 0.126 / 0.030 / 0.060 | 0.052 / 0.127 / 0.030 / 0.061 | -0.001 / -0.001 / -0.001 / +0.000 | +0.000 / +0.002 / +0.000 / +0.001 |
| own lift rel. R4 vs R0 | | | | -1% / -1% / +0% / -1% | |
| validity / length (R4) | | | 1.0 / 15 | | |
| R4 controls: mask on N-patch premask vs CURRENT / lift-order / UOT premask (max abs diff) | | | 0.0e+00 / 1.4e-09 / 0.0e+00 | | |
| R4 plan argmax == R0 (patches) | | | 0.698 | | |

## COCO grounding (router_probe, deployment, GT maps, 1,000 held-out rows; mass ratio, chance 1)

| reading | R0 | R3 | R4 |
|---|---|---|---|
| primary-object map, per slot | 1.911 / 0.758 / 0.895 / 0.508 | 1.750 / 0.812 / 0.946 / 0.597 | 2.029 / 0.762 / 0.924 / 0.503 |
| other-object map, per slot | 0.993 / 1.183 / 1.134 / 0.755 | 0.993 / 1.167 / 1.143 / 0.811 | 1.012 / 1.193 / 1.196 / 0.773 |
| foreground map, per slot | 1.560 / 0.905 / 0.959 / 0.637 | 1.468 / 0.930 / 0.990 / 0.707 | 1.637 / 0.904 / 0.985 / 0.638 |
| slots reached per patch | 2.889 | 4.000 | 2.852 |
| patches reaching one slot | 0.066 | 0.000 | 0.069 |
| slot overlap | 0.502 | 0.640 | 0.485 |
| slot token cosine | 0.767 | 0.849 | 0.750 |

Nothing trained; no test, terminal or pin access.
