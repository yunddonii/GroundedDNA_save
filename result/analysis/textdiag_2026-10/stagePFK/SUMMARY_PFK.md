# PFK — Frozen CLIP Keys added to CURRENT (FK) and to Pair BCE + Uncertainty (PFK), vs CURRENT (seed 42 screen)

FK = CURRENT + routing_space clip_dense + both epsilons x .15. PFK = PCM1 + the same flags. Slot values stay residual; no marginal relaxation. Caption routing anchors are raw CLIP caption embeddings (no whitening, no text adapter on the routing path), and the teacher plan has no trainable input.
Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0. PCM1 is the stored stagePCM summary.

## coco_T10W15

| reading | CURRENT | PCM1 | FK | PFK |
|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5667 | 0.6197 | 0.5770 |
| U/N BIOG | 0.4637 | 0.5679 | 0.4351 | 0.6584 |
| U/N tuple | 0.5104 | 0.7947 | 0.5146 | 0.9060 |
| pair | 1.466e-03 | 1.081e-03 | 1.730e-03 | 4.576e-04 |
| S4 | 0.5936 | 0.4060 | 0.5272 | 0.8801 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.448 / 3.973 / 1.978 / 5.526 | 3.951 / 3.865 / 3.677 / 4.656 | 6.634 / 4.048 / 6.545 / 6.413 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.495 / 0.575 / 0.435 / 0.555 | 0.565 / 0.656 / 0.535 / 0.603 | 0.541 / 0.634 / 0.491 / 0.598 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.080 / 0.028 / 0.017 / 0.187 | 0.092 / 0.031 / 0.026 / 0.139 | 0.095 / 0.036 / 0.018 / 0.194 |

**FK vs CURRENT.** mAP -0.0064; U/N -0.0286; pair +18.0%; P(collision given no shared label) 9.936e-05 -> 1.262e-04 (+27.0%); largest bucket 105 -> 132; S4 -0.0664; own rel -35.8% / -23.2% / -0.8% / -10.2%; AP +0.0093 / -0.0023 / -0.0445 / +0.0195; near rel +19.9% / -12.5% / -19.9% / +3.8%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**PFK vs CURRENT.** mAP -0.0490; U/N +0.1948; pair -68.8%; P(collision given no shared label) 9.936e-05 -> 5.027e-05 (-49.4%); largest bucket 105 -> 62; S4 +0.2865; own rel +7.8% / -19.6% / +76.5% / +23.6%; AP -0.0144 / -0.0235 / -0.0885 / +0.0145; near rel +23.6% / +0.6% / -43.0% / +44.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PFK − PCM1 (adding the frozen keys to Pair BCE + Uncertainty).** mAP +0.0102; U/N +0.0906; pair -57.7%; S4 +0.4741; own rel +49.1% / +1.9% / +230.9% / +16.1%; AP +0.0465 / +0.0595 / +0.0560 / +0.0439.

PFK last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.67, 0.42, 0.5127; local slot 2 0.71, 0.63, 0.7017; local action 0.29, 0.63, 0.2863; local scene 0.74, 0.19, 0.3529; text primary 0.69, 0.00, 0.1157; text slot 2 0.72, 0.00, 0.1206; text action 0.30, 0.00, 0.0616; text scene 0.76, 0.00, 0.0960. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.04998230189085007, 'old': 0.01528654433786869, 'ratio': 3.2696926593780518}, 'local': {'new': 0.024416765198111534, 'old': 0.004431062377989292, 'ratio': 5.510363578796387}}.

## nus_base

| reading | CURRENT | PCM1 | FK | PFK |
|---|---|---|---|---|
| mAP@R | 0.6929 | 0.6943 | 0.7031 | 0.6943 |
| U/N BIOG | 0.5484 | 0.7314 | 0.4642 | 0.7244 |
| U/N tuple | 0.6213 | 0.9520 | 0.5254 | 0.9562 |
| pair | 1.335e-03 | 5.078e-04 | 2.154e-03 | 4.256e-04 |
| S4 | 0.7002 | 0.6557 | 0.6048 | 1.1067 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 3.851 / 2.817 / 4.892 / 4.020 | 6.375 / 2.974 / 6.252 / 5.168 | 8.876 / 4.197 / 6.695 / 5.685 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.340 / 0.735 / 0.577 / 0.492 | 0.436 / 0.704 / 0.623 / 0.518 | 0.428 / 0.798 / 0.605 / 0.527 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.039 / 0.244 / 0.025 / 0.118 | 0.043 / 0.233 / 0.057 / 0.121 | 0.033 / 0.317 / 0.046 / 0.108 |

**FK vs CURRENT.** mAP +0.0102; U/N -0.0841; pair +61.3%; P(collision given no shared label) 1.993e-04 -> 3.976e-04 (+99.5%); largest bucket 212 -> 233; S4 -0.0954; own rel -1.1% / -10.1% / -21.6% / +1.9%; AP +0.0108 / -0.0440 / -0.0201 / +0.0044; near rel -15.5% / -7.1% / +114.0% / -16.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**PFK vs CURRENT.** mAP +0.0015; U/N +0.1761; pair -68.1%; P(collision given no shared label) 1.993e-04 -> 5.680e-05 (-71.5%); largest bucket 212 -> 123; S4 +0.4065; own rel +37.7% / +26.9% / -16.1% / +12.1%; AP +0.0032 / +0.0501 / -0.0383 / +0.0140; near rel -35.2% / +26.5% / +72.2% / -25.8%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PFK − PCM1 (adding the frozen keys to Pair BCE + Uncertainty).** mAP -0.0000; U/N -0.0070; pair -16.2%; S4 +0.4510; own rel +130.5% / +49.0% / +36.9% / +41.4%; AP +0.0882 / +0.0630 / +0.0277 / +0.0354.

PFK last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.55, 0.4643; local slot 2 0.79, 0.13, 0.3071; local action 0.37, 0.59, 0.3905; local scene 0.75, 0.14, 0.2414; text primary 0.72, 0.00, 0.0774; text slot 2 0.81, 0.00, 0.0255; text action 0.39, 0.00, 0.0702; text scene 0.77, 0.00, 0.0744. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06112902984023094, 'old': 0.014947566203773022, 'ratio': 4.089563846588135}, 'local': {'new': 0.031865231692790985, 'old': 0.004696523770689964, 'ratio': 6.784854888916016}}.

## flickr25k_base

| reading | CURRENT | PCM1 | FK | PFK |
|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7657 | 0.7551 | 0.7608 |
| U/N BIOG | 0.5364 | 0.6384 | 0.5362 | 0.7227 |
| U/N tuple | 0.6333 | 0.9247 | 0.6411 | 0.9509 |
| pair | 1.959e-03 | 1.015e-03 | 2.079e-03 | 5.409e-04 |
| S4 | 0.4470 | 0.3793 | 0.4679 | 0.8073 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.937 / 2.267 / 2.715 / 1.974 | 5.868 / 2.255 / 3.777 / 3.537 | 5.887 / 3.120 / 3.314 / 4.124 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.352 / 0.701 / 0.472 / 0.460 | 0.433 / 0.684 / 0.517 / 0.511 | 0.424 / 0.741 / 0.479 / 0.520 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.050 / 0.151 / 0.025 / 0.054 | 0.057 / 0.131 / 0.027 / 0.074 | 0.061 / 0.159 / 0.025 / 0.052 |

**FK vs CURRENT.** mAP +0.0127; U/N -0.0002; pair +6.2%; P(collision given no shared label) 1.503e-04 -> 1.320e-04 (-12.2%); largest bucket 72 -> 107; S4 +0.0209; own rel -1.3% / -0.1% / -16.8% / +0.7%; AP +0.0247 / +0.0044 / -0.0178 / -0.0322; near rel +9.0% / +2.6% / -14.3% / +21.4%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**PFK vs CURRENT.** mAP +0.0183; U/N +0.1862; pair -72.4%; P(collision given no shared label) 1.503e-04 -> 8.591e-05 (-42.8%); largest bucket 72 -> 53; S4 +0.3603; own rel -1.0% / +38.2% / -27.0% / +17.4%; AP +0.0153 / +0.0610 / -0.0555 / -0.0233; near rel +15.7% / +24.4% / -18.1% / -15.4%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PFK − PCM1 (adding the frozen keys to Pair BCE + Uncertainty).** mAP -0.0048; U/N +0.0842; pair -46.7%; S4 +0.4280; own rel +19.2% / +37.6% / +22.1% / +108.9%; AP +0.0720 / +0.0406 / +0.0067 / +0.0596.

PFK last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.54, 0.5387; local slot 2 0.63, 0.29, 0.1540; local action 0.38, 0.60, 0.1049; local scene 0.34, 0.46, 0.1515; text primary 0.72, 0.00, 0.0246; text slot 2 0.65, 0.00, 0.0105; text action 0.39, 0.00, 0.0212; text scene 0.35, 0.00, 0.0125. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06811609119176865, 'old': 0.015079325996339321, 'ratio': 4.517184257507324}, 'local': {'new': 0.03297832980751991, 'old': 0.004751408006995916, 'ratio': 6.940748691558838}}.

Seed-42 screen: FK 0 / 3 pass, advance-eligible 0 / 3; PFK 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other dense or relation designs. A pass does not isolate a cause: PFK changes input, relation, local second-view term, loss form, routing space and epsilon together. PFK − PCM1 and FK − CURRENT are one seed, not an interaction test. Nothing starts automatically from this result.
