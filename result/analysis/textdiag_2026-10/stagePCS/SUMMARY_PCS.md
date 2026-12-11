# PCS — PCM1 with two fixed train-derived multipliers on the new BCE terms, vs CURRENT and vs original PCM1 (seed 42 screen)

Selection-informed: this control was chosen after seeing the original failures. The multipliers come only from recorded first-batch training gradients: gamma_path = 1 / original PCM1 ratio. Local: global / 5 + sum_m[gamma_local BCE_m + VIB_m] / 5. Text: mean_m[gamma_text BCE_m + VIB_m].
Everything else is PCM1. PCM0 was not rerun, so this says nothing about uncertainty at the new scale. Equal first-batch force does not mean equal force later: magnitudes change in training and nothing is reweighted. A result here does not prove that scale caused the original failures.
Relation: a noisy pseudo-label from training captions, sharing the semantic endpoints' vocabulary, so a gain there is caption-defined, not independent visual truth. Not a reproduction of PCME++. Final BIOG, validation queries -> full opt_train DB, existing scorers, AP at hash 0. CURRENT and original PCM1 outputs reused.

## coco_T10W15

| reading | CURRENT | original PCM1 | scaled PCM1 |
|---|---|---|---|
| mAP@R | 0.6260 | 0.5667 | 0.5411 |
| U/N tuple / RAW / BIOG | 0.510 / 0.470 / 0.464 | 0.795 / 0.587 / 0.568 | 0.671 / 0.519 / 0.489 |
| pair tuple / RAW / BIOG | 1.26e-03 / 1.43e-03 / 1.47e-03 | 1.50e-04 / 9.26e-04 / 1.08e-03 | 5.53e-04 / 1.42e-03 / 2.25e-03 |
| P(collision given no shared label) | 9.936e-05 | 1.503e-04 | 1.015e-03 |
| largest bucket | 105 | 104 | 190 |
| S4 | 0.5936 | 0.4060 | 0.2313 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.448 / 3.973 / 1.978 / 5.526 | 3.571 / 3.313 / 4.086 / 5.405 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.495 / 0.575 / 0.435 / 0.555 | 0.478 / 0.600 / 0.499 / 0.549 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.080 / 0.028 / 0.017 / 0.187 | 0.072 / 0.024 / 0.017 / 0.167 |

**Scaled PCM1 vs CURRENT.** mAP -0.0849; U/N +0.0257; total pair +53.7%; P(collision given no shared label) +921.7%; S4 -0.3623; own rel -42.0% / -34.2% / +10.2% / +4.2%; AP -0.0783 / -0.0577 / -0.0807 / -0.0347; near rel -6.3% / -33.6% / -47.0% / +24.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**Scaled PCM1 vs original PCM1 (the scale change only).** mAP -0.0256; U/N -0.0786; total pair +108.5%; P(collision given no shared label) +575.4%; S4 -0.1747; own rel -19.7% / -16.6% / +106.6% / -2.2%; AP -0.0173 / +0.0253 / +0.0638 / -0.0054; near rel -10.5% / -14.6% / +2.7% / -10.8%.

Multipliers {'local': 0.18058891658808993, 'text': 0.30222493921532556}. First-batch gradient new / old {'text': {'new': 0.015331254340708256, 'old': 0.01533125527203083, 'ratio': 0.9999999403953552}, 'local': {'new': 0.004393845330923796, 'old': 0.004393845330923796, 'ratio': 1.0}}. Last-epoch p+ / p-, known, rows without a positive, s std, clamp: local primary 0.50 / 0.022, 0.67, 0.42, 0.516, 0.0000; local slot 2 0.57 / 0.011, 0.71, 0.63, 0.561, 0.0000; local action 0.54 / 0.024, 0.29, 0.63, 0.301, 0.0000; local scene 0.58 / 0.034, 0.74, 0.19, 0.345, 0.0000; text primary 0.84 / 0.011, 0.69, 0.00, 0.104, 0.0000; text slot 2 0.81 / 0.009, 0.72, 0.00, 0.097, 0.0000; text action 0.93 / 0.008, 0.30, 0.00, 0.093, 0.0000; text scene 0.88 / 0.013, 0.76, 0.00, 0.093, 0.0000. Skipped terms: 0.

## nus_base

| reading | CURRENT | original PCM1 | scaled PCM1 |
|---|---|---|---|
| mAP@R | 0.6929 | 0.6943 | 0.6834 |
| U/N tuple / RAW / BIOG | 0.621 / 0.566 / 0.548 | 0.952 / 0.745 / 0.731 | 0.916 / 0.748 / 0.716 |
| pair tuple / RAW / BIOG | 7.35e-04 / 1.28e-03 / 1.33e-03 | 1.77e-05 / 4.88e-04 / 5.08e-04 | 4.34e-05 / 3.32e-04 / 3.81e-04 |
| P(collision given no shared label) | 1.993e-04 | 6.492e-05 | 5.000e-05 |
| largest bucket | 212 | 138 | 66 |
| S4 | 0.7002 | 0.6557 | 0.4675 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 3.851 / 2.817 / 4.892 / 4.020 | 5.398 / 2.618 / 4.072 / 4.176 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.340 / 0.735 / 0.577 / 0.492 | 0.380 / 0.703 / 0.579 / 0.481 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.039 / 0.244 / 0.025 / 0.118 | 0.041 / 0.217 / 0.036 / 0.098 |

**Scaled PCM1 vs CURRENT.** mAP -0.0094; U/N +0.1680; total pair -71.4%; P(collision given no shared label) -74.9%; S4 -0.2327; own rel -16.2% / -20.9% / -49.0% / -17.7%; AP -0.0452 / -0.0444 / -0.0635 / -0.0321; near rel -18.1% / -13.6% / +36.9% / -32.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**Scaled PCM1 vs original PCM1 (the scale change only).** mAP -0.0109; U/N -0.0150; total pair -24.9%; P(collision given no shared label) -23.0%; S4 -0.1882; own rel +40.2% / -7.1% / -16.8% / +3.9%; AP +0.0398 / -0.0315 / +0.0025 / -0.0108; near rel +7.2% / -11.2% / +42.3% / -16.9%.

Multipliers {'local': 0.1397186455642179, 'text': 0.24608071237842946}. First-batch gradient new / old {'text': {'new': 0.014831719920039177, 'old': 0.014831720851361752, 'ratio': 0.9999999403953552}, 'local': {'new': 0.004524481017142534, 'old': 0.004524481017142534, 'ratio': 1.0}}. Last-epoch p+ / p-, known, rows without a positive, s std, clamp: local primary 0.31 / 0.016, 0.71, 0.55, 0.583, 0.0000; local slot 2 0.74 / 0.038, 0.79, 0.13, 0.360, 0.0000; local action 0.51 / 0.028, 0.37, 0.59, 0.546, 0.0000; local scene 0.56 / 0.046, 0.75, 0.14, 0.299, 0.0000; text primary 0.64 / 0.016, 0.72, 0.00, 0.062, 0.0000; text slot 2 0.95 / 0.009, 0.81, 0.00, 0.043, 0.0000; text action 0.74 / 0.027, 0.39, 0.00, 0.037, 0.0000; text scene 0.79 / 0.026, 0.77, 0.00, 0.054, 0.0000. Skipped terms: 0.

## flickr25k_base

| reading | CURRENT | original PCM1 | scaled PCM1 |
|---|---|---|---|
| mAP@R | 0.7425 | 0.7657 | 0.7680 |
| U/N tuple / RAW / BIOG | 0.633 / 0.558 / 0.536 | 0.925 / 0.648 / 0.638 | 0.866 / 0.529 / 0.520 |
| pair tuple / RAW / BIOG | 1.31e-03 / 1.86e-03 / 1.96e-03 | 8.64e-05 / 1.01e-03 / 1.02e-03 | 1.52e-04 / 1.49e-03 / 1.53e-03 |
| P(collision given no shared label) | 1.503e-04 | 5.405e-05 | 6.632e-05 |
| largest bucket | 72 | 57 | 74 |
| S4 | 0.4470 | 0.3793 | 0.4081 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.937 / 2.267 / 2.715 / 1.974 | 4.218 / 2.302 / 1.845 / 2.616 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.352 / 0.701 / 0.472 / 0.460 | 0.316 / 0.676 / 0.467 / 0.467 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.050 / 0.151 / 0.025 / 0.054 | 0.032 / 0.126 / 0.026 / 0.061 |

**Scaled PCM1 vs CURRENT.** mAP +0.0255; U/N -0.0162; total pair -22.1%; P(collision given no shared label) -55.9%; S4 -0.0389; own rel -29.0% / +2.0% / -59.3% / -25.6%; AP -0.0923 / -0.0043 / -0.0681 / -0.0763; near rel -39.8% / -1.4% / -17.4% / -1.1%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible.

**Scaled PCM1 vs original PCM1 (the scale change only).** mAP +0.0024; U/N -0.1182; total pair +50.2%; P(collision given no shared label) +22.7%; S4 +0.0288; own rel -14.6% / +1.5% / -32.0% / +32.5%; AP -0.0356 / -0.0248 / -0.0059 / +0.0066; near rel -36.7% / -16.3% / +2.3% / +12.2%.

Multipliers {'local': 0.1433932633161798, 'text': 0.2168606051368351}. First-batch gradient new / old {'text': {'new': 0.01497555896639824, 'old': 0.01497555896639824, 'ratio': 1.0}, 'local': {'new': 0.004715408198535442, 'old': 0.004715407732874155, 'ratio': 1.0000001192092896}}. Last-epoch p+ / p-, known, rows without a positive, s std, clamp: local primary 0.19 / 0.025, 0.71, 0.54, 0.317, 0.0000; local slot 2 0.66 / 0.037, 0.63, 0.29, 0.181, 0.0000; local action 0.19 / 0.030, 0.38, 0.60, 0.190, 0.0000; local scene 0.38 / 0.057, 0.34, 0.46, 0.108, 0.0000; text primary 0.32 / 0.037, 0.72, 0.00, 0.039, 0.0000; text slot 2 0.93 / 0.010, 0.65, 0.00, 0.027, 0.0000; text action 0.41 / 0.048, 0.39, 0.00, 0.037, 0.0000; text scene 0.66 / 0.049, 0.35, 0.00, 0.043, 0.0000. Skipped terms: 0.

Seed-42 screen: 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other relation designs. A difference from original PCM1 is the effect of these two constants under one seed; it does not show that scale caused the original failures. Nothing starts automatically from this result.
