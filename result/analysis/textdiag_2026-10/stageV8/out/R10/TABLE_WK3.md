# Stage V8 round 10 — WK3 (CPD + lambda_wasserstein .45) vs CPD, seed 42

plan_W_diagnosis_20261125.md v2 section 3. Final global-first DNA, existing scorers, validation rows only; one seed, one k. Seed-extension candidate table against CPD seed 42; not a test, not an adoption, not a contribution claim. The CURRENT-referenced screen stays in out/WK3/COMPARE.md.

## Per dataset x axis (CPD / WK3)

| dataset | axis | E1 | precision | U1 | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.2263 / 0.1569 | 0.2439 / 0.2082 | 2.954e-02 / 2.512e-02 | 0.5668 / 0.5187 | 1.0000 / 1.0000 |
| coco_T10W15 | slot 2 | 0.1124 / 0.1318 | 0.1009 / 0.1114 | 2.395e-02 / 2.514e-02 | 0.6567 / 0.6678 | 0.9980 / 0.9990 |
| coco_T10W15 | action | 0.2302 / 0.2459 | 0.0700 / 0.0897 | 4.935e-02 / 4.026e-02 | 0.5442 / 0.5679 | 1.0000 / 0.9980 |
| coco_T10W15 | scene | 0.1693 / 0.1676 | 0.4421 / 0.3968 | 1.708e-02 / 2.037e-02 | 0.6183 / 0.5975 | 1.0000 / 0.9990 |
| nus_base | primary | 0.1649 / 0.1965 | 0.1652 / 0.1608 | 2.153e-02 / 2.651e-02 | 0.4322 / 0.4296 | 0.9981 / 1.0000 |
| nus_base | slot 2 | 0.1640 / 0.1769 | 0.4492 / 0.5159 | 3.348e-02 / 2.763e-02 | 0.7373 / 0.7447 | 0.9952 / 1.0000 |
| nus_base | action | 0.4126 / 0.2750 | 0.1788 / 0.1633 | 4.732e-02 / 3.516e-02 | 0.6471 / 0.6250 | 1.0000 / 0.9990 |
| nus_base | scene | 0.1988 / 0.1637 | 0.3515 / 0.3584 | 2.441e-02 / 1.951e-02 | 0.5240 / 0.5261 | 1.0000 / 0.9990 |
| flickr25k_base | primary | 0.1336 / 0.1850 | 0.1351 / 0.1680 | 2.520e-02 / 2.700e-02 | 0.4141 / 0.4081 | 1.0000 / 1.0000 |
| flickr25k_base | slot 2 | 0.1074 / 0.1784 | 0.2030 / 0.2381 | 4.112e-02 / 5.568e-02 | 0.6765 / 0.7053 | 0.9940 / 0.9980 |
| flickr25k_base | action | 0.1550 / 0.1743 | 0.0785 / 0.0712 | 3.046e-02 / 3.806e-02 | 0.5329 / 0.5190 | 0.9980 / 0.9820 |
| flickr25k_base | scene | 0.1068 / 0.1564 | 0.1385 / 0.1645 | 2.895e-02 / 3.465e-02 | 0.5267 / 0.5109 | 0.9900 / 0.9920 |

## Per dataset (CPD / WK3)

| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 |
|---|---|---|---|---|---|
| coco_T10W15 | 0.6171 / 0.6112 | 0.4221 / 0.3350 | 2.330e-03 / 3.193e-03 | 1.365e-04 / 2.795e-04 | 0.4292 / 0.3563 |
| nus_base | 0.7012 / 0.6943 | 0.5086 / 0.5255 | 1.393e-03 / 1.074e-03 | 2.575e-04 / 2.166e-04 | 0.6759 / 0.6767 |
| flickr25k_base | 0.7482 / 0.7487 | 0.5620 / 0.5296 | 1.920e-03 / 1.900e-03 | 1.671e-04 / 2.300e-04 | 0.3474 / 0.5267 |

## Seed-extension candidate items (WK3 vs CPD)

| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CPD − .01 | no-label ≤ CPD | mAP@R ≥ CPD − .008 | items |
|---|---|---|---|---|---|---|
| coco_T10W15 | 2 (NA 0) | 2 (NA 0) | True (0.5965 → 0.5879) | False | True (-0.0059) | not met |
| nus_base | 2 (NA 0) | 2 (NA 0) | True (0.5851 → 0.5813) | True | True (-0.0069) | not met |
| flickr25k_base | 3 (NA 0) | 4 (NA 0) | True (0.5375 → 0.5358) | False | True (+0.0005) | not met |
| all | items met on 0 / 3 → seed-extension candidate: False | | | | | |

## Mechanism (reported only, never counted)

| dataset | final epoch | train Wasserstein CPD / WK3 (unweighted) |
|---|---|---|
| coco_T10W15 | 44 | 0.5452 / 0.4012 |
| nus_base | 9 | 0.5817 / 0.4281 |
| flickr25k_base | 9 | 0.6098 / 0.4053 |

