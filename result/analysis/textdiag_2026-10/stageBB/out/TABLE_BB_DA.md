# Stage BB D-a — VB2 (CLIP vision blocks 10-11 trained) vs FZ (same prefix path, frozen), seed 42

plan_backbone_adaptation_20261125.md v2.1. Final global-first DNA, existing scorers, validation rows only; one seed. Seed-extension candidate table against FZ (the direct control); not a test, not an adoption, not a contribution claim. Flickr near / E1 / precision: no extra DB rows (same cohort for FZ and VB2 only).

## Per dataset x axis (FZ / VB2)

| dataset | axis | E1 | precision | U1 | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.2165 / 0.2105 | 0.2271 / 0.2641 | 3.102e-02 / 2.470e-02 | 0.5540 / 0.5675 | 1.0000 / 0.9990 |
| coco_T10W15 | slot 2 | 0.1790 / 0.1101 | 0.1099 / 0.0953 | 3.468e-02 / 2.498e-02 | 0.6621 / 0.6415 | 0.9990 / 0.9990 |
| coco_T10W15 | action | 0.1991 / 0.2153 | 0.0657 / 0.0866 | 4.562e-02 / 3.665e-02 | 0.5548 / 0.5683 | 0.9990 / 0.9990 |
| coco_T10W15 | scene | 0.1726 / 0.1669 | 0.4026 / 0.4482 | 2.048e-02 / 1.643e-02 | 0.5993 / 0.6155 | 0.9980 / 0.9990 |
| nus_base | primary | 0.1836 / 0.2470 | 0.1625 / 0.2021 | 2.446e-02 / 2.521e-02 | 0.4313 / 0.4623 | 0.9990 / 1.0000 |
| nus_base | slot 2 | 0.1406 / 0.1378 | 0.4462 / 0.3593 | 2.904e-02 / 4.088e-02 | 0.7281 / 0.7252 | 0.9971 / 0.9952 |
| nus_base | action | 0.2937 / 0.4757 | 0.1706 / 0.1702 | 3.563e-02 / 5.790e-02 | 0.6183 / 0.6259 | 0.9971 / 0.9990 |
| nus_base | scene | 0.1817 / 0.1869 | 0.3394 / 0.3351 | 2.354e-02 / 2.467e-02 | 0.5174 / 0.5191 | 0.9990 / 0.9990 |
| flickr25k_base | primary | 0.1570 / 0.1117 | 0.1536 / 0.1130 | 2.472e-02 / 2.506e-02 | 0.4164 / 0.4064 | 1.0000 / 1.0000 |
| flickr25k_base | slot 2 | 0.1480 / 0.1215 | 0.2298 / 0.2184 | 4.840e-02 / 4.242e-02 | 0.6979 / 0.6850 | 1.0000 / 0.9960 |
| flickr25k_base | action | 0.1604 / 0.2075 | 0.0543 / 0.0682 | 4.294e-02 / 4.363e-02 | 0.5109 / 0.5603 | 0.9960 / 0.9980 |
| flickr25k_base | scene | 0.0943 / 0.1158 | 0.1447 / 0.1488 | 2.459e-02 / 2.921e-02 | 0.5061 / 0.4996 | 0.9960 / 1.0000 |

## Per dataset (FZ / VB2)

| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 |
|---|---|---|---|---|---|
| coco_T10W15 | 0.6120 / 0.6150 | 0.4313 / 0.4897 | 2.192e-03 / 1.704e-03 | 1.475e-04 / 1.035e-04 | 0.5045 / 0.4616 |
| nus_base | 0.6907 / 0.6866 | 0.5084 / 0.4786 | 1.615e-03 / 1.447e-03 | 2.828e-04 / 2.276e-04 | 0.5835 / 0.7042 |
| flickr25k_base | 0.7428 / 0.7432 | 0.5676 / 0.4811 | 1.742e-03 / 2.253e-03 | 1.402e-04 / 1.983e-04 | 0.3499 / 0.3068 |

## Seed-extension candidate items (VB2 vs FZ; rule = stageV8/table_wk3.candidacy_one)

| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ FZ − .01 | no-label ≤ FZ | mAP@R ≥ FZ − .008 | items |
|---|---|---|---|---|---|---|
| coco_T10W15 | 3 (NA 0) | 1 (NA 0) | True (0.5926 → 0.5982) | True | True (+0.0029) | not met |
| nus_base | 1 (NA 0) | 3 (NA 0) | True (0.5738 → 0.5831) | True | True (-0.0041) | not met |
| flickr25k_base | 2 (NA 0) | 2 (NA 0) | True (0.5328 → 0.5378) | False | True (+0.0004) | not met |
| all | items met on 0 / 3 → seed-extension candidate: False | | | | | |

## FZ vs historical CPD (path effect of the prefix input; reported only, not a verdict)

| dataset | mAP@R FZ / CPD | mean decoding AP FZ / CPD | no-label collision FZ / CPD |
|---|---|---|---|
| coco_T10W15 | 0.6120 / 0.6171 | 0.5926 / 0.5965 | 1.475e-04 / 1.365e-04 |
| nus_base | 0.6907 / 0.7012 | 0.5738 / 0.5851 | 2.828e-04 / 2.575e-04 |
| flickr25k_base | 0.7428 / 0.7482 | 0.5328 / 0.5375 | 1.402e-04 / 1.671e-04 |

