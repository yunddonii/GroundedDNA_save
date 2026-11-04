# Router screen R0-R3 — no training, seed 42 (deployment plan replaced; values, anchors, epsilon, lambdas, codebooks, heads, BIOG, IDs fixed)

R0 current (UOT + confidence-adaptive top-p); R1 the same UOT plan, no post-plan mask; R2 per-image spherical k-means K = 4 on the routing keys ->
the same UOT with membership-count mass, lifted to patches, no mask; R3 K = 8. Validation protocol (queries -> DB = opt_train; nothing was
fitted). Global-first BIOG. Axes primary / slot 2 / action / scene. The screen shifts the VQ input distribution of a model trained on R0; a
drop is not a verdict on a retrained reader. Descriptive, one seed, no test.

## coco_T10W15

| reading | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| val mAP@R (BIOG) | 0.6260 | 0.6249 (-0.0011) | 0.6179 (-0.0081) | 0.6232 (-0.0028) |
| U/N (BIOG) | 0.464 | 0.430 (-0.034) | 0.443 (-0.020) | 0.440 (-0.023) |
| pair collision (BIOG) | 1.47e-03 | 1.74e-03 | 1.64e-03 | 1.64e-03 |
| tuple U_K/N | 0.510 | 0.474 | 0.485 | 0.483 |
| S4 | 0.594 | 0.516 (-0.078) | 0.471 (-0.123) | 0.541 (-0.052) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 | 4.868 / 4.618 / 4.011 / 4.834 | 4.116 / 4.262 / 4.347 / 4.155 | 4.948 / 4.696 / 4.262 / 4.588 |
| own lift rel. to R0 | — | -21% / -8% / +8% / -7% | -33% / -15% / +17% / -20% | -20% / -7% / +15% / -12% |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 | 0.541 / 0.649 / 0.582 / 0.576 | 0.526 / 0.644 / 0.570 / 0.557 | 0.542 / 0.653 / 0.577 / 0.571 |
| P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 | 0.077 / 0.037 / 0.033 / 0.133 | 0.078 / 0.038 / 0.033 / 0.130 | 0.078 / 0.038 / 0.033 / 0.131 |
| validity / length | n/r | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |
| plan argmax == R0 (patch level) | 1 | 1.000 | 0.571 | 0.681 |
| slot mass fraction | — | 0.250 / 0.253 / 0.240 / 0.257 | 0.250 / 0.255 / 0.236 / 0.259 | 0.250 / 0.254 / 0.237 / 0.259 |
| largest cluster (patches of 196) / min cluster / empty events | — | — | 109.4 / 1 / 0 | 73.0 / 1 / 0 |
| internal UOT control max |diff| vs premask | — | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## nus_base

| reading | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| val mAP@R (BIOG) | 0.6929 | 0.6892 (-0.0037) | 0.6820 (-0.0109) | 0.6865 (-0.0064) |
| U/N (BIOG) | 0.548 | 0.484 (-0.065) | 0.489 (-0.059) | 0.495 (-0.054) |
| pair collision (BIOG) | 1.33e-03 | 1.70e-03 | 1.71e-03 | 1.66e-03 |
| tuple U_K/N | 0.621 | 0.558 | 0.556 | 0.564 |
| S4 | 0.700 | 0.581 (-0.120) | 0.401 (-0.299) | 0.567 (-0.134) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 | 5.241 / 2.921 / 7.415 / 4.584 | 4.731 / 2.232 / 5.673 / 4.162 | 5.053 / 2.841 / 7.652 / 4.487 |
| own lift rel. to R0 | — | -19% / -12% / -7% / -10% | -27% / -33% / -29% / -18% | -22% / -14% / -4% / -12% |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 | 0.410 / 0.731 / 0.640 / 0.499 | 0.397 / 0.706 / 0.617 / 0.492 | 0.410 / 0.725 / 0.639 / 0.494 |
| P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 | 0.048 / 0.238 / 0.026 / 0.137 | 0.049 / 0.213 / 0.030 / 0.136 | 0.048 / 0.233 / 0.025 / 0.137 |
| validity / length | n/r | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |
| plan argmax == R0 (patch level) | 1 | 1.000 | 0.589 | 0.725 |
| slot mass fraction | — | 0.263 / 0.233 / 0.240 / 0.264 | 0.266 / 0.229 / 0.238 / 0.267 | 0.265 / 0.231 / 0.238 / 0.266 |
| largest cluster (patches of 196) / min cluster / empty events | — | — | 110.8 / 1 / 0 | 67.0 / 1 / 0 |
| internal UOT control max |diff| vs premask | — | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## flickr25k_base

| reading | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| val mAP@R (BIOG) | 0.7425 | 0.7409 (-0.0016) | 0.7386 (-0.0039) | 0.7407 (-0.0018) |
| U/N (BIOG) | 0.536 | 0.497 (-0.040) | 0.487 (-0.049) | 0.500 (-0.036) |
| pair collision (BIOG) | 1.96e-03 | 2.44e-03 | 2.56e-03 | 2.41e-03 |
| tuple U_K/N | 0.633 | 0.588 | 0.578 | 0.592 |
| S4 | 0.447 | 0.388 (-0.059) | 0.359 (-0.088) | 0.389 (-0.058) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 | 5.597 / 2.193 / 4.441 / 3.304 | 5.380 / 2.152 / 4.538 / 3.135 | 5.617 / 2.169 / 4.488 / 3.290 |
| own lift rel. to R0 | — | -6% / -3% / -2% / -6% | -9% / -5% / +0% / -11% | -6% / -4% / -1% / -6% |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 | 0.416 / 0.674 / 0.529 / 0.541 | 0.410 / 0.669 / 0.517 / 0.522 | 0.417 / 0.675 / 0.524 / 0.537 |
| P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 | 0.051 / 0.126 / 0.030 / 0.061 | 0.051 / 0.125 / 0.030 / 0.059 | 0.052 / 0.126 / 0.030 / 0.060 |
| validity / length | n/r | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |
| plan argmax == R0 (patch level) | 1 | 1.000 | 0.553 | 0.698 |
| slot mass fraction | — | 0.258 / 0.241 / 0.254 / 0.247 | 0.259 / 0.238 / 0.255 / 0.247 | 0.258 / 0.239 / 0.255 / 0.247 |
| largest cluster (patches of 196) / min cluster / empty events | — | — | 128.2 / 1 / 0 | 79.3 / 1 / 0 |
| internal UOT control max |diff| vs premask | — | 0.0e+00 | 0.0e+00 | 0.0e+00 |

## COCO grounding (router_probe, deployment mode D, 1,000 held-out rows, GT maps; mass ratio, chance 1)

| reading | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| primary-object map, per slot | 1.911 / 0.758 / 0.895 / 0.508 | 1.674 / 0.808 / 0.916 / 0.602 | 1.581 / 0.847 / 0.979 / 0.682 | 1.750 / 0.812 / 0.946 / 0.597 |
| other-object map, per slot | 0.993 / 1.183 / 1.134 / 0.755 | 0.981 / 1.145 / 1.103 / 0.803 | 0.999 / 1.115 / 1.102 / 0.896 | 0.993 / 1.167 / 1.143 / 0.811 |
| foreground map, per slot | 1.560 / 0.905 / 0.959 / 0.637 | 1.413 / 0.928 / 0.963 / 0.708 | 1.371 / 0.939 / 1.008 / 0.771 | 1.468 / 0.930 / 0.990 / 0.707 |
| slots reached per patch (k mean) | 2.889 | 4.000 | 4.000 | 4.000 |
| patches reaching one slot | 0.066 | 0.000 | 0.000 | 0.000 |
| slot overlap (histogram intersection) | 0.502 | 0.648 | 0.674 | 0.640 |
| slot token cosine | 0.767 | 0.855 | 0.861 | 0.849 |

Nothing trained; no test, terminal or pin access.
