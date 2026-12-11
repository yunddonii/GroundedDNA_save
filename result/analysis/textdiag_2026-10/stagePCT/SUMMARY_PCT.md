# PCT — CURRENT with only the text-DNA CE replaced by the mean-only pair BCE, vs CURRENT (seed 42 screen)

Selection-informed. Inputs aug0 / aug1, both forwards and EMA writes, all global and local CIB terms, lambdas, text-code KL and everything else stay on the CURRENT path. A path-level change: relation, CE vs BCE and normalization change together, so it is not a pure false-negative ablation. Not a reproduction of PCME++; no variance head or VIB.
Scale: one constant per run, gamma = old CE gradient norm / new BCE gradient norm at the same i_n on the first training batch, fixed afterward. That matches only the first-batch representation gradient, not total updates or later gradients. Augmentation and local false negatives remain, so this does not test whether the two problems are solved.
The relation is a noisy pseudo-label from training captions, sharing the semantic endpoints' vocabulary: a gain there is caption-defined, not independent visual truth. P(collision given no shared label) is a conditional proxy, kept separate from total pair. Final BIOG, validation queries -> full opt_train DB, existing scorers, AP at hash 0. Adoption is judged only against CURRENT.

## coco_T10W15

| reading | CURRENT | PCT |
|---|---|---|
| mAP@R | 0.6260 | 0.6075 |
| U/N tuple / RAW / BIOG | 0.510 / 0.470 / 0.464 | 0.531 / 0.463 / 0.455 |
| pair tuple / RAW / BIOG | 1.26e-03 / 1.43e-03 / 1.47e-03 | 1.14e-03 / 1.48e-03 / 1.53e-03 |
| P(collision given no shared label) | 9.936e-05 | 9.749e-05 |
| singleton fraction / largest bucket | 0.351 / 105 | 0.341 / 116 |
| S4 | 0.5936 | 0.7488 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 7.507 / 4.279 / 5.164 / 6.043 |
| codon AP, hash 0 (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.563 / 0.658 / 0.569 / 0.594 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.086 / 0.026 / 0.018 / 0.211 |
| codeword AP, hash 0 (post-hoc reading, not a screen item) | 0.563 / 0.682 / 0.594 / 0.611 | 0.575 / 0.673 / 0.585 / 0.640 |

**PCT vs CURRENT.** mAP -0.0186; U/N -0.0084; total pair +4.2%; P(collision given no shared label) -1.9%; S4 +0.1552; own rel +21.9% / -15.0% / +39.3% / +16.5%; AP +0.0074 / -0.0004 / -0.0105 / +0.0102; near rel +12.5% / -27.9% / -43.3% / +57.5%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

Calibration: gamma 0.2997539021579891, unscaled new / old 3.336, post-scale 1.0000, old norm 0.01534, shape [64, 4, 12], i_n fingerprint 605c07552b6c9a40.

Last-epoch text relation (p+ / p-, known share): primary 0.76 / 0.016, 0.69; slot 2 0.75 / 0.012, 0.72; action 0.84 / 0.017, 0.30; scene 0.81 / 0.020, 0.76. Skipped terms: 0. per_epoch.loss is the BCE before gamma.

## nus_base

| reading | CURRENT | PCT |
|---|---|---|
| mAP@R | 0.6929 | 0.7022 |
| U/N tuple / RAW / BIOG | 0.621 / 0.566 / 0.548 | 0.607 / 0.545 / 0.535 |
| pair tuple / RAW / BIOG | 7.35e-04 / 1.28e-03 / 1.33e-03 | 7.75e-04 / 9.31e-04 / 1.03e-03 |
| P(collision given no shared label) | 1.993e-04 | 1.466e-04 |
| singleton fraction / largest bucket | 0.435 / 212 | 0.422 / 113 |
| S4 | 0.7002 | 0.8624 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 10.766 / 3.624 / 6.577 / 6.166 |
| codon AP, hash 0 (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.435 / 0.760 / 0.634 / 0.535 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.038 / 0.288 / 0.066 / 0.125 |
| codeword AP, hash 0 (post-hoc reading, not a screen item) | 0.444 / 0.758 / 0.661 / 0.561 | 0.461 / 0.762 / 0.647 / 0.566 |

**PCT vs CURRENT.** mAP +0.0094; U/N -0.0133; total pair -22.6%; P(collision given no shared label) -26.5%; S4 +0.1622; own rel +67.1% / +9.6% / -17.6% / +21.5%; AP +0.0094 / +0.0127 / -0.0084 / +0.0214; near rel -25.3% / +14.9% / +148.4% / -13.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible.

Calibration: gamma 0.24719042520916157, unscaled new / old 4.045, post-scale 1.0000, old norm 0.01495, shape [64, 4, 12], i_n fingerprint a00336aa235d4010.

Last-epoch text relation (p+ / p-, known share): primary 0.65 / 0.016, 0.72; slot 2 0.80 / 0.035, 0.81; action 0.61 / 0.042, 0.39; scene 0.65 / 0.044, 0.77. Skipped terms: 0. per_epoch.loss is the BCE before gamma.

## flickr25k_base

| reading | CURRENT | PCT |
|---|---|---|
| mAP@R | 0.7425 | 0.7514 |
| U/N tuple / RAW / BIOG | 0.633 / 0.558 / 0.536 | 0.631 / 0.556 / 0.546 |
| pair tuple / RAW / BIOG | 1.31e-03 / 1.86e-03 / 1.96e-03 | 1.13e-03 / 1.82e-03 / 1.90e-03 |
| P(collision given no shared label) | 1.503e-04 | 1.811e-04 |
| singleton fraction / largest bucket | 0.428 / 72 | 0.440 / 72 |
| S4 | 0.4470 | 0.6264 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 8.043 / 2.600 / 5.020 / 3.789 |
| codon AP, hash 0 (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.414 / 0.679 / 0.545 / 0.545 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.069 / 0.178 / 0.026 / 0.084 |
| codeword AP, hash 0 (post-hoc reading, not a screen item) | 0.417 / 0.705 / 0.549 / 0.559 | 0.423 / 0.700 / 0.553 / 0.565 |

**PCT vs CURRENT.** mAP +0.0090; U/N +0.0093; total pair -2.8%; P(collision given no shared label) +20.5%; S4 +0.1794; own rel +35.3% / +15.2% / +10.6% / +7.8%; AP +0.0051 / -0.0013 / +0.0108 / +0.0022; near rel +31.9% / +39.1% / -15.5% / +37.1%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✓; decoding AP delta >= -.005 every axis ✓; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible.

Calibration: gamma 0.19476997934733195, unscaled new / old 5.134, post-scale 1.0000, old norm 0.01486, shape [64, 4, 12], i_n fingerprint cce7708ac12a0eaf.

Last-epoch text relation (p+ / p-, known share): primary 0.54 / 0.025, 0.72; slot 2 0.71 / 0.040, 0.65; action 0.46 / 0.044, 0.39; scene 0.65 / 0.051, 0.35. Skipped terms: 0. per_epoch.loss is the BCE before gamma.

Seed-42 screen: 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other relation designs. A pass does not isolate a cause and does not solve augmentation or local false negatives. Nothing starts automatically from this result.
