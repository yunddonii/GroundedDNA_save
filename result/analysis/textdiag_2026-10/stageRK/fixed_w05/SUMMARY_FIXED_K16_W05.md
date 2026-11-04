# FIXED-K16 x existing W .05 (COCO; decision_fixed_k16_existing_w_20261104)

R4K16 held fixed (rk_score_k16.py b29e0200); the only varied existing hyperparameter is lambda_wasserstein: .05 (already trained COCO
parents, seeds 42-44, N44) vs .15 (CURRENT). Final global-first BIOG, validation queries -> full opt_train DB. R0(W05) = the stored readouts
(fresh R0 parity passed within 1e-6). Per seed and means (SD), n = 3, selection-informed, no significance claim. PREREGISTRATION.md.

## D05 = K16(W05) - R0(W05)  [verdict (a): own parent]

| seed | mAP Δ | tuple / RAW / BIOG U/N Δ | pair Δ | S4 Δ | own rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel |
|---|---|---|---|---|---|---|---|
| 42 | -0.0013 | +0.0124 / +0.0122 / +0.0131 | -6.31e-05 | +0.0109 | +2.0% / -3.8% / +9.4% / -9.6% | -0.0007 / -0.0048 / +0.0008 / -0.0037 | +6.9% / -1.3% / +5.7% / -3.8% |
| 43 | +0.0030 | +0.0058 / +0.0072 / +0.0081 | -1.02e-04 | +0.0111 | +2.6% / -3.8% / +13.8% / -3.3% | +0.0007 / -0.0055 / -0.0045 / -0.0071 | +2.6% / +3.8% / +3.3% / +0.3% |
| 44 | -0.0013 | +0.0111 / +0.0097 / +0.0098 | -9.60e-05 | -0.0164 | +1.3% / -9.7% / -5.5% / -3.3% | +0.0037 / -0.0098 / -0.0048 / -0.0013 | +2.5% / +0.9% / +13.2% / +0.6% |

Means (SD): mAP Δ +0.0001 (0.0025); BIOG U/N Δ +0.0103 (0.0025); pair Δ -8.71e-05 (down 3/3); S4 Δ +0.0019 (0.0158)
mean own rel +2.0% / -5.8% / +5.9% / -5.4%; mean decoding AP Δ +0.0012 / -0.0067 / -0.0028 / -0.0040; mean near rel +4.0% / +1.1% / +7.4% / -0.9%
guard: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own rel >= -.05 every axis ✗; decoding AP >= -.005 every axis ✗; near rel >= -.05 every axis ✓ -> FAIL; gain: mean U/N >= +.010 ✓; mean pair < 0 ✓

## D15 = K16(W15) - R0(W15)  [recorded K16]

| seed | mAP Δ | tuple / RAW / BIOG U/N Δ | pair Δ | S4 Δ | own rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel |
|---|---|---|---|---|---|---|---|
| 42 | -0.0024 | +0.0113 / +0.0100 / +0.0103 | -9.28e-05 | +0.0105 | -0.3% / -0.4% / +2.3% / -5.3% | -0.0027 / -0.0055 / -0.0079 / -0.0075 | +2.1% / -0.2% / -1.0% / -0.3% |
| 43 | -0.0001 | +0.0059 / +0.0061 / +0.0051 | -7.25e-05 | -0.0184 | -1.0% / -10.5% / +1.2% / -7.1% | -0.0041 / -0.0057 / -0.0026 / -0.0059 | +1.3% / -2.7% / -2.1% / -2.5% |
| 44 | -0.0023 | +0.0122 / +0.0109 / +0.0123 | -1.16e-04 | -0.0144 | -0.3% / -1.9% / -3.7% / -4.7% | -0.0007 / -0.0050 / -0.0072 / +0.0008 | -1.1% / -3.1% / -1.0% / +0.7% |

Means (SD): mAP Δ -0.0016 (0.0013); BIOG U/N Δ +0.0093 (0.0037); pair Δ -9.39e-05 (down 3/3); S4 Δ -0.0074 (0.0157)
mean own rel -0.5% / -4.3% / -0.1% / -5.7%; mean decoding AP Δ -0.0025 / -0.0054 / -0.0059 / -0.0042; mean near rel +0.8% / -2.0% / -1.4% / -0.7%

## R0(W05) - original CURRENT

| seed | mAP Δ | tuple / RAW / BIOG U/N Δ | pair Δ | S4 Δ | own rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel |
|---|---|---|---|---|---|---|---|
| 42 | -0.0364 | +0.0338 / +0.0318 / +0.0267 | -2.75e-04 | -0.0902 | -24.1% / -32.7% / -16.4% / -12.5% | +0.0008 / +0.0099 / -0.0037 / -0.0012 | -20.8% / -16.5% / -3.2% / -4.5% |
| 43 | -0.0213 | +0.0409 / +0.0260 / +0.0197 | -1.77e-04 | +0.0227 | -10.8% / -2.1% / -30.7% / +9.8% | -0.0201 / -0.0162 / +0.0025 / -0.0334 | -1.5% / -14.2% / -6.4% / +2.7% |
| 44 | -0.0053 | +0.0479 / +0.0508 / +0.0494 | -4.86e-04 | +0.0434 | +11.9% / -37.1% / +22.4% / -4.9% | +0.0141 / -0.0048 / -0.0162 / -0.0081 | -15.7% / -1.4% / -38.2% / +10.5% |

Means (SD): mAP Δ -0.0210 (0.0156); BIOG U/N Δ +0.0319 (0.0156); pair Δ -3.13e-04 (down 3/3); S4 Δ -0.0080 (0.0719)
mean own rel -7.7% / -24.0% / -8.2% / -2.5%; mean decoding AP Δ -0.0018 / -0.0037 / -0.0058 / -0.0142; mean near rel -12.7% / -10.7% / -15.9% / +2.9%

## K16(W05) - original CURRENT  [verdict (b): final candidate]

| seed | mAP Δ | tuple / RAW / BIOG U/N Δ | pair Δ | S4 Δ | own rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel |
|---|---|---|---|---|---|---|---|
| 42 | -0.0378 | +0.0462 / +0.0440 / +0.0398 | -3.38e-04 | -0.0793 | -22.5% / -35.3% / -8.5% / -20.9% | +0.0001 / +0.0051 / -0.0029 / -0.0049 | -15.3% / -17.6% / +2.3% / -8.1% |
| 43 | -0.0183 | +0.0467 / +0.0332 / +0.0278 | -2.79e-04 | +0.0338 | -8.5% / -5.8% / -21.1% / +6.2% | -0.0194 / -0.0216 / -0.0020 / -0.0405 | +1.1% / -11.0% / -3.3% / +3.1% |
| 44 | -0.0066 | +0.0590 / +0.0604 / +0.0592 | -5.82e-04 | +0.0270 | +13.3% / -43.2% / +15.7% / -8.0% | +0.0177 / -0.0146 / -0.0210 / -0.0094 | -13.6% / -0.5% / -30.0% / +11.2% |

Means (SD): mAP Δ -0.0209 (0.0158); BIOG U/N Δ +0.0423 (0.0159); pair Δ -4.00e-04 (down 3/3); S4 Δ -0.0062 (0.0634)
mean own rel -5.9% / -28.1% / -4.6% / -7.6%; mean decoding AP Δ -0.0005 / -0.0104 / -0.0086 / -0.0183; mean near rel -9.3% / -9.7% / -10.3% / +2.0%
guard: mAP >= -.008 ✗; U/N >= -.05 ✓; S4 >= 0 ✗; own rel >= -.05 every axis ✗; decoding AP >= -.005 every axis ✗; near rel >= -.05 every axis ✗ -> FAIL; gain: mean U/N >= +.010 ✓; mean pair < 0 ✓

## Interaction D05 - D15 (per seed; descriptive)

| seed | mAP | BIOG U/N | pair | S4 | own rel (pp) | decoding AP | near rel (pp) |
|---|---|---|---|---|---|---|---|
| 42 | +0.0011 | +0.0028 | +2.97e-05 | +0.0004 | +2.4 / -3.4 / +7.1 / -4.3 | +0.0021 / +0.0007 / +0.0087 / +0.0038 | +4.8 / -1.1 / +6.8 / -3.5 |
| 43 | +0.0031 | +0.0030 | -2.98e-05 | +0.0295 | +3.6 / +6.7 / +12.7 / +3.8 | +0.0048 / +0.0002 / -0.0019 / -0.0012 | +1.3 / +6.5 / +5.3 / +2.8 |
| 44 | +0.0010 | -0.0026 | +2.03e-05 | -0.0020 | +1.6 / -7.7 / -1.7 / +1.5 | +0.0044 / -0.0047 / +0.0024 / -0.0021 | +3.6 / +4.0 / +14.2 / -0.0 |

Mean interaction: mAP +0.0017; UB +0.0011; pair +6.73e-06; S4 +0.0093

## Reading

- (a) R4K16 on its own W .05 parent: guards FAIL, gain ✓.
- (b) R4K16 on W .05 vs ORIGINAL CURRENT (the only reading that could count as a COCO rescue): guards FAIL, gain ✓.
- Only the COCO cell is examined; Flickr's K16 gain miss and the other cells are unchanged, so no outcome here makes R4K16 a three-dataset
  candidate. The interaction is an observation at one alternative value of one existing h (n = 3): it neither establishes general
  tunability nor shows that other existing h values are futile. No adoption, W .30, other dataset, threshold change or test read follows.
