# R4-REPEAT — the fixed no-training R4 (K8 cluster UOT + CURRENT adaptive top-p) on seeds 42 (reused) / 43 / 44 vs each own CURRENT parent

Selection-informed exploratory repetition (the seed-42 near-threshold result motivated it), not independent confirmation. Validation
queries -> full opt_train DB, final global-first BIOG, existing scorers through rk_score.py --mode R4 (unchanged). Paired deltas per seed from
the matched parent, before rounding; mean and descriptive SD over n = 3 (no significance claim). The seed-42 FAIL is preserved. No adoption,
extra seeds, alternative K, trained-router restart or combination follows from this file.

## coco_T10W15

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near P(share\|d=1) rel | tuple→RAW→BIOG U/N CURRENT → R4 |
|---|---|---|---|---|---|---|---|---|
| 42 | -0.0055 | +0.0178 | -1.26e-04 | +0.0069 | +0.5% / -1.1% / +5.1% / -4.6% | -0.0033 / +0.0012 / -0.0086 / -0.0061 | -0.7% / -1.0% / +1.9% / -1.0% | 0.510 / 0.470 / 0.464 → 0.528 / 0.488 / 0.481 |
| 43 | -0.0025 | +0.0107 | -7.67e-05 | -0.0222 | +1.2% / -14.9% / +9.2% / -12.2% | -0.0081 / -0.0080 / +0.0023 / -0.0044 | +2.5% / +2.6% / +6.8% / -5.8% | 0.502 / 0.473 / 0.462 → 0.513 / 0.485 / 0.473 |
| 44 | -0.0033 | +0.0144 | -9.05e-05 | -0.0429 | -2.2% / -9.2% / +1.3% / -10.4% | -0.0040 / -0.0176 / -0.0050 / -0.0060 | -4.0% / -7.1% / -2.8% / +1.6% | 0.503 / 0.459 / 0.451 → 0.517 / 0.472 / 0.465 |
- 3-seed mean mAP Δ: -0.0038 (SD 0.0015)
- 3-seed mean U/N Δ: +0.0143 (SD 0.0036)
- 3-seed mean pair Δ: -0.0001 (SD 0.0000)
- 3-seed mean S4 Δ: -0.0194 (SD 0.0250)

### pooled 3 seeds (42-44)
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✗; mean own-lift rel >= -.05 every axis ✗ -> FAIL
mean own-lift rel -0.2% / -8.4% / +5.2% / -9.1%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True, True], pair-down [True, True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✗; mean near rel >= -.05 every axis ✓ -> FAIL; mean decoding AP Δ -0.0051 / -0.0081 / -0.0038 / -0.0055; mean near rel -0.7% / -1.8% / +2.0% / -1.7%

### new seeds 43 / 44 only
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✗; mean own-lift rel >= -.05 every axis ✗ -> FAIL
mean own-lift rel -0.5% / -12.0% / +5.2% / -11.3%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True], pair-down [True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✗; mean near rel >= -.05 every axis ✓ -> FAIL; mean decoding AP Δ -0.0060 / -0.0128 / -0.0014 / -0.0052; mean near rel -0.7% / -2.2% / +2.0% / -2.1%

## nus_base

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near P(share\|d=1) rel | tuple→RAW→BIOG U/N CURRENT → R4 |
|---|---|---|---|---|---|---|---|---|
| 42 | -0.0025 | +0.0356 | -1.49e-04 | +0.0027 | +0.5% / -5.4% / +8.0% / +2.9% | -0.0075 / -0.0177 / -0.0025 / -0.0004 | -2.5% / -7.6% / +1.3% / -2.1% | 0.621 / 0.566 / 0.548 → 0.653 / 0.600 / 0.584 |
| 43 | -0.0022 | +0.0248 | -1.17e-04 | -0.0052 | -7.4% / +0.1% / +4.2% / -7.9% | -0.0020 / -0.0044 / -0.0069 / -0.0095 | -1.9% / +2.3% / +7.9% / -0.7% | 0.611 / 0.561 / 0.546 → 0.631 / 0.585 / 0.571 |
| 44 | -0.0026 | +0.0266 | -1.21e-04 | -0.0521 | -8.3% / -2.4% / -4.8% / -5.8% | -0.0048 / -0.0088 / -0.0055 / -0.0073 | -2.1% / -2.7% / +2.6% / -1.6% | 0.603 / 0.558 / 0.544 → 0.631 / 0.585 / 0.571 |
- 3-seed mean mAP Δ: -0.0024 (SD 0.0002)
- 3-seed mean U/N Δ: +0.0290 (SD 0.0058)
- 3-seed mean pair Δ: -0.0001 (SD 0.0000)
- 3-seed mean S4 Δ: -0.0182 (SD 0.0296)

### pooled 3 seeds (42-44)
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✗; mean own-lift rel >= -.05 every axis ✗ -> FAIL
mean own-lift rel -5.1% / -2.6% / +2.5% / -3.6%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True, True], pair-down [True, True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✗; mean near rel >= -.05 every axis ✓ -> FAIL; mean decoding AP Δ -0.0048 / -0.0103 / -0.0050 / -0.0057; mean near rel -2.2% / -2.7% / +3.9% / -1.5%

### new seeds 43 / 44 only
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✗; mean own-lift rel >= -.05 every axis ✗ -> FAIL
mean own-lift rel -7.8% / -1.2% / -0.3% / -6.8%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True], pair-down [True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✗; mean near rel >= -.05 every axis ✓ -> FAIL; mean decoding AP Δ -0.0034 / -0.0066 / -0.0062 / -0.0084; mean near rel -2.0% / -0.2% / +5.2% / -1.1%

## flickr25k_base

| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near P(share\|d=1) rel | tuple→RAW→BIOG U/N CURRENT → R4 |
|---|---|---|---|---|---|---|---|---|
| 42 | -0.0008 | +0.0171 | -1.62e-04 | +0.0017 | -0.9% / -1.1% / +0.3% / -0.7% | +0.0057 / +0.0001 / -0.0120 / -0.0013 | -1.7% / -0.6% / -1.7% / +0.2% | 0.633 / 0.558 / 0.536 → 0.648 / 0.574 / 0.554 |
| 43 | -0.0011 | +0.0176 | -1.42e-04 | +0.0159 | +3.9% / +0.1% / +1.3% / -0.5% | +0.0020 / +0.0047 / +0.0071 / -0.0096 | +1.1% / +1.2% / +0.9% / +0.2% | 0.665 / 0.591 / 0.582 → 0.679 / 0.608 / 0.599 |
| 44 | +0.0003 | +0.0127 | -1.58e-04 | +0.0072 | +0.1% / -0.5% / -0.2% / -2.9% | +0.0025 / +0.0014 / -0.0009 / -0.0002 | -0.2% / -0.6% / +4.6% / +0.4% | 0.643 / 0.574 / 0.562 → 0.655 / 0.586 / 0.574 |
- 3-seed mean mAP Δ: -0.0005 (SD 0.0007)
- 3-seed mean U/N Δ: +0.0158 (SD 0.0027)
- 3-seed mean pair Δ: -0.0002 (SD 0.0000)
- 3-seed mean S4 Δ: +0.0083 (SD 0.0072)

### pooled 3 seeds (42-44)
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✓; mean own-lift rel >= -.05 every axis ✓ -> PASS
mean own-lift rel +1.0% / -0.5% / +0.5% / -1.3%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True, True], pair-down [True, True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✓; mean near rel >= -.05 every axis ✓ -> PASS; mean decoding AP Δ +0.0034 / +0.0020 / -0.0019 / -0.0037; mean near rel -0.3% / +0.0% / +1.3% / +0.3%

### new seeds 43 / 44 only
general screen: mean mAP delta >= -.008 ✓; mean U/N delta >= -.05 ✓; mean S4 delta >= 0 ✓; mean own-lift rel >= -.05 every axis ✓ -> PASS
mean own-lift rel +2.0% / -0.2% / +0.5% / -1.7%
collision signal (mean U/N up and mean pair down): yes; seed U/N-up [True, True], pair-down [True, True]
semantic protection (separate; decision_r4_rg8 section 4): mean decoding AP delta >= -.005 every axis ✓; mean near rel >= -.05 every axis ✓ -> PASS; mean decoding AP Δ +0.0023 / +0.0030 / +0.0031 / -0.0049; mean near rel +0.4% / +0.3% / +2.7% / +0.3%

## Verdict

- coco_T10W15: pooled general FAIL, collision signal yes, semantic protection FAIL; new 43/44 general FAIL
- nus_base: pooled general FAIL, collision signal yes, semantic protection FAIL; new 43/44 general FAIL
- flickr25k_base: pooled general PASS, collision signal yes, semantic protection PASS; new 43/44 general PASS

Seed-42 record (SUMMARY_RK_R4_s42.md): general screen FAIL on NUS slot-2 own lift (-5.44 %); unchanged. Passing any screen here is a
diagnostic result for the 11/4 review, not adoption; weak-axis AP / near, OFF-controlled meaning, absolute reliability and composition are
assessed separately. No test, terminal or pin access; nothing trained.
