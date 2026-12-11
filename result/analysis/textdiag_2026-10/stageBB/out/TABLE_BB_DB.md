# Stage BB D-b — VTB2 (CLIP vision + text blocks 10-11 trained) vs FZ (same prefix path, frozen), seed 42

DB_TEXT_CONSUMERS v3.1 §7. Final global-first DNA, existing scorers, one seed; no official or sealed test split. Seed-extension candidate table against FZ; not a test, not an adoption, not a contribution claim.

Populations: near / E1 / U1 / precision / S4 = validation rows 1,000 / 1,050 / 500 (Flickr without the extra DB rows; one cohort for FZ, VB2 and VTB2); decoding AP = fitted on opt_train, read on validation; mAP@R = validation queries vs the opt_train gallery 9,000 / 9,450 / 4,500; whole-code collision, P(collision | no shared label), U/N = the opt_train DB.

## Per dataset x axis (FZ / VTB2)

| dataset | axis | E1 | precision | U1 | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.2165 / 0.2602 | 0.2271 / 0.2051 | 3.102e-02 / 4.247e-02 | 0.5540 / 0.5701 | 1.0000 / 1.0000 |
| coco_T10W15 | slot 2 | 0.1790 / 0.1432 | 0.1099 / 0.0864 | 3.468e-02 / 3.618e-02 | 0.6621 / 0.6569 | 0.9990 / 1.0000 |
| coco_T10W15 | action | 0.1991 / 0.3744 | 0.0657 / 0.1074 | 4.562e-02 / 5.020e-02 | 0.5548 / 0.5856 | 0.9990 / 1.0000 |
| coco_T10W15 | scene | 0.1726 / 0.1970 | 0.4026 / 0.3904 | 2.048e-02 / 2.459e-02 | 0.5993 / 0.6230 | 0.9980 / 0.9990 |
| nus_base | primary | 0.1836 / 0.2273 | 0.1625 / 0.1745 | 2.446e-02 / 2.779e-02 | 0.4313 / 0.4485 | 0.9990 / 1.0000 |
| nus_base | slot 2 | 0.1406 / 0.1291 | 0.4462 / 0.4322 | 2.904e-02 / 2.823e-02 | 0.7281 / 0.7399 | 0.9971 / 0.9962 |
| nus_base | action | 0.2937 / 0.2835 | 0.1706 / 0.1649 | 3.563e-02 / 3.585e-02 | 0.6183 / 0.6352 | 0.9971 / 1.0000 |
| nus_base | scene | 0.1817 / 0.1675 | 0.3394 / 0.3195 | 2.354e-02 / 2.374e-02 | 0.5174 / 0.5126 | 0.9990 / 0.9971 |
| flickr25k_base | primary | 0.1570 / 0.1316 | 0.1536 / 0.1314 | 2.472e-02 / 2.486e-02 | 0.4164 / 0.4120 | 1.0000 / 0.9980 |
| flickr25k_base | slot 2 | 0.1480 / 0.1700 | 0.2298 / 0.1979 | 4.840e-02 / 6.721e-02 | 0.6979 / 0.6874 | 1.0000 / 0.9980 |
| flickr25k_base | action | 0.1604 / 0.1922 | 0.0543 / 0.0754 | 4.294e-02 / 3.622e-02 | 0.5109 / 0.5594 | 0.9960 / 0.9980 |
| flickr25k_base | scene | 0.0943 / 0.1065 | 0.1447 / 0.1283 | 2.459e-02 / 3.191e-02 | 0.5061 / 0.5073 | 0.9960 / 0.9940 |

## Per dataset (FZ / VTB2)

| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 |
|---|---|---|---|---|---|
| coco_T10W15 | 0.6120 / 0.6211 | 0.4313 / 0.4984 | 2.192e-03 / 1.277e-03 | 1.475e-04 / 6.574e-05 | 0.5045 / 0.6360 |
| nus_base | 0.6907 / 0.6859 | 0.5084 / 0.4633 | 1.615e-03 / 1.714e-03 | 2.828e-04 / 2.406e-04 | 0.5835 / 0.5956 |
| flickr25k_base | 0.7428 / 0.7318 | 0.5676 / 0.4820 | 1.742e-03 / 2.206e-03 | 1.402e-04 / 1.744e-04 | 0.3499 / 0.3645 |

## Seed-extension candidate items (VTB2 vs FZ; rule = stageV8/table_wk3.candidacy_one)

| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ FZ − .01 | no-label ≤ FZ | mAP@R ≥ FZ − .008 | items |
|---|---|---|---|---|---|---|
| coco_T10W15 | 1 (NA 0) | 3 (NA 0) | True (0.5926 → 0.6089) | True | True (+0.0090) | not met |
| nus_base | 1 (NA 0) | 1 (NA 0) | True (0.5738 → 0.5841) | True | True (-0.0048) | not met |
| flickr25k_base | 1 (NA 0) | 3 (NA 0) | True (0.5328 → 0.5415) | False | False (-0.0111) | not met |
| all | items met on 0 / 3 → seed-extension candidate: False | | | | | |

## VTB2 − VB2 (additional text-path comparison between separately trained runs; single seed; NO verdict)

Not shown: E-T2 did not pass (chain status rc ['10']). VTB2 − VB2 is not used even as a text-path comparison (v3.1 §8).

