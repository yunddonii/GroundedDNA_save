# R4K16-3S — the fixed R4 with K = 16 (deploy-only cluster UOT + CURRENT adaptive top-p) on all nine CURRENT parents (seeds 42 / 43 / 44)

Only algorithm change vs the reviewed R4 (rk_score.py b91efe73): K 8 -> 16 (diagnostics-only diff in DIAG_DIFF.txt). Validation queries -> full
opt_train DB, final global-first BIOG, existing scorers. All nine K16 results are new (manifest.txt); paired with each seed's own CURRENT.
Means of paired deltas, SD descriptive (n = 3, selection-informed follow-up on reused validation, no significance claim).

## coco_T10W15

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel | tuple→RAW→BIOG U/N CURRENT → K16 | P(coll given no label) / P(no label given coll) CURRENT → K16 |
|---|---|---|---|---|---|---|---|---|---|
| 42 | -0.0024 | +0.0103 | -9.28e-05 | +0.0105 | -0.3% / -0.4% / +2.3% / -5.3% | -0.0027 / -0.0055 / -0.0079 / -0.0075 | +2.1% / -0.2% / -1.0% / -0.3% | 0.510 / 0.470 / 0.464 → 0.522 / 0.480 / 0.474 | 9.936e-05 / 4.390e-02 → 9.025e-05 / 4.257e-02 |
| 43 | -0.0001 | +0.0051 | -7.25e-05 | -0.0184 | -1.0% / -10.5% / +1.2% / -7.1% | -0.0041 / -0.0057 / -0.0026 / -0.0059 | +1.3% / -2.7% / -2.1% / -2.5% | 0.502 / 0.473 / 0.462 → 0.508 / 0.479 / 0.467 | 7.878e-05 / 3.397e-02 → 7.336e-05 / 3.324e-02 |
| 44 | -0.0023 | +0.0123 | -1.16e-04 | -0.0144 | -0.3% / -1.9% / -3.7% / -4.7% | -0.0007 / -0.0050 / -0.0072 / +0.0008 | -1.1% / -3.1% / -1.0% / +0.7% | 0.503 / 0.459 / 0.451 → 0.516 / 0.470 / 0.463 | 1.493e-04 / 5.496e-02 → 1.379e-04 / 5.436e-02 |

Means (SD): mAP Δ -0.0016 (0.0013); U/N Δ +0.0093 (0.0037); pair Δ -9.39e-05; S4 Δ -0.0074 (0.0157)
mean own-lift rel -0.5% / -4.3% / -0.1% / -5.7%; mean decoding AP Δ -0.0025 / -0.0054 / -0.0059 / -0.0042; mean near rel +0.8% / -2.0% / -1.4% / -0.7%
guard: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP >= -.005 every axis ✗; near rel >= -.05 every axis ✓; valid 1.0 / 15 every seed ✓ -> FAIL
worthwhile gain (this dataset): mean U/N >= +.010 ✗; mean pair < 0 ✓

## nus_base

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel | tuple→RAW→BIOG U/N CURRENT → K16 | P(coll given no label) / P(no label given coll) CURRENT → K16 |
|---|---|---|---|---|---|---|---|---|---|
| 42 | -0.0004 | +0.0172 | -6.83e-05 | +0.0094 | -1.6% / -2.8% / +3.1% / +2.7% | -0.0081 / -0.0056 / -0.0025 / +0.0000 | +1.3% / -5.5% / +7.0% / -1.3% | 0.621 / 0.566 / 0.548 → 0.639 / 0.583 / 0.566 | 1.993e-04 / 7.912e-02 → 1.828e-04 / 7.650e-02 |
| 43 | -0.0012 | +0.0129 | -6.44e-05 | +0.0028 | -1.6% / -3.0% / -0.6% / -2.4% | -0.0029 / -0.0017 / -0.0058 / -0.0009 | -0.8% / +0.5% / +0.3% / -2.2% | 0.611 / 0.561 / 0.546 → 0.621 / 0.574 / 0.559 | 1.878e-04 / 1.012e-01 → 1.592e-04 / 9.184e-02 |
| 44 | -0.0014 | +0.0140 | -5.23e-05 | -0.0109 | -2.9% / +1.8% / -2.7% / -2.4% | +0.0014 / +0.0003 / +0.0005 / -0.0028 | -0.6% / -0.1% / +3.2% / -0.6% | 0.603 / 0.558 / 0.544 → 0.617 / 0.573 / 0.558 | 1.707e-04 / 8.543e-02 → 1.614e-04 / 8.499e-02 |

Means (SD): mAP Δ -0.0010 (0.0005); U/N Δ +0.0147 (0.0023); pair Δ -6.17e-05; S4 Δ +0.0004 (0.0104)
mean own-lift rel -2.0% / -1.3% / -0.1% / -0.7%; mean decoding AP Δ -0.0032 / -0.0023 / -0.0026 / -0.0012; mean near rel -0.0% / -1.7% / +3.5% / -1.4%
guard: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own-lift rel >= -.05 every axis ✓; decoding AP >= -.005 every axis ✓; near rel >= -.05 every axis ✓; valid 1.0 / 15 every seed ✓ -> PASS
worthwhile gain (this dataset): mean U/N >= +.010 ✓; mean pair < 0 ✓

## flickr25k_base

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel | tuple→RAW→BIOG U/N CURRENT → K16 | P(coll given no label) / P(no label given coll) CURRENT → K16 |
|---|---|---|---|---|---|---|---|---|---|
| 42 | -0.0015 | +0.0100 | -1.20e-04 | +0.0038 | -0.6% / +0.6% / +0.2% / -2.0% | -0.0026 / -0.0025 / -0.0059 / -0.0028 | +0.6% / -0.4% / -0.5% / +1.1% | 0.633 / 0.558 / 0.536 → 0.642 / 0.566 / 0.546 | 1.503e-04 / 3.520e-02 → 1.378e-04 / 3.438e-02 |
| 43 | -0.0002 | +0.0091 | -1.21e-04 | +0.0027 | +0.9% / -0.0% / -1.8% / +0.2% | +0.0057 / +0.0028 / +0.0040 / +0.0013 | +1.5% / +0.9% / -1.0% / +0.8% | 0.665 / 0.591 / 0.582 → 0.676 / 0.600 / 0.591 | 1.219e-04 / 3.265e-02 → 1.195e-04 / 3.444e-02 |
| 44 | -0.0006 | +0.0078 | -1.15e-04 | +0.0110 | +0.4% / +0.9% / -0.8% / -0.6% | +0.0021 / +0.0065 / -0.0034 / +0.0023 | -0.5% / -0.3% / +3.1% / +0.6% | 0.643 / 0.574 / 0.562 → 0.652 / 0.582 / 0.569 | 2.112e-04 / 5.061e-02 → 1.955e-04 / 4.982e-02 |

Means (SD): mAP Δ -0.0008 (0.0007); U/N Δ +0.0090 (0.0011); pair Δ -1.18e-04; S4 Δ +0.0058 (0.0045)
mean own-lift rel +0.2% / +0.5% / -0.8% / -0.8%; mean decoding AP Δ +0.0018 / +0.0022 / -0.0017 / +0.0002; mean near rel +0.5% / +0.0% / +0.5% / +0.8%
guard: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own-lift rel >= -.05 every axis ✓; decoding AP >= -.005 every axis ✓; near rel >= -.05 every axis ✓; valid 1.0 / 15 every seed ✓ -> PASS
worthwhile gain (this dataset): mean U/N >= +.010 ✗; mean pair < 0 ✓

## Verdict

- pair collision down on 9 of 9 seed-dataset pairs (required >= 8): ✓
- guards per dataset (COCO / NUS / Flickr): FAIL / PASS / PASS; worthwhile gain per dataset: ✗ / ✓ / ✗
- R4K16-3S: FAIL (2 / 3 datasets pass the guards) -> retire this fixed follow-up

Context (not a control): the K8 R4-REPEAT 3-seed means were mAP −.0038 / −.0024 / −.0005, U/N +.0143 / +.0290 / +.0158, S4 −.0194 / −.0182 /
+.0083 (SUMMARY_RK_R4_REPEAT.md). K = N is not guaranteed to reproduce CURRENT when ties / duplicate keys leave clusters empty. No other K,
threshold, training, combination or seed follows from this file; no test, terminal or pin access.
