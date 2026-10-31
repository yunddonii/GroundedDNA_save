# Addendum COMP — held-out composition (primary x scene) on the global-first DNA

U = held-out images all of whose (primary, scene) element pairs never co-occur in the model's training captions (trainer rows = decoder fit rows,
checked); S = all pairs seen >= 5 times. Recovery = a true element in the top-5 of that slot's codon-only ranking. Observational; no test.

## coco

scope: {'trainer_opt_rows': 9000, 'decoder_fit_rows': 9000, 'identical': True}; held-out classes U 8 / S 485 / mixed 315 / no element 192

| seed | joint recovery U: ON / OFF | ON − OFF on U [95 % CI] | joint recovery S: ON / OFF | element-matched U − S: primary (n) / scene (n) |
|---|---|---|---|---|
| 42 | 0.125 / 0.000 | +0.125 [+0.000, +0.375] | 0.757 / 0.619 | — (0) / — (0) |
| 43 | 0.125 / 0.000 | +0.125 [+0.000, +0.375] | 0.748 / 0.631 | — (0) / — (0) |
| 44 | 0.125 / 0.000 | +0.125 [+0.000, +0.375] | 0.777 / 0.680 | — (0) / — (0) |

Pre-registered reading: INCONCLUSIVE (support below the pre-registered minimum)

## nus

scope: {'trainer_opt_rows': 9450, 'decoder_fit_rows': 9450, 'identical': True}; held-out classes U 7 / S 516 / mixed 358 / no element 169

| seed | joint recovery U: ON / OFF | ON − OFF on U [95 % CI] | joint recovery S: ON / OFF | element-matched U − S: primary (n) / scene (n) |
|---|---|---|---|---|
| 42 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.581 / 0.568 | — (0) / — (0) |
| 43 | 0.143 / 0.000 | +0.143 [+0.000, +0.429] | 0.605 / 0.535 | — (0) / — (0) |
| 44 | 0.143 / 0.000 | +0.143 [+0.000, +0.429] | 0.570 / 0.548 | — (0) / — (0) |

Pre-registered reading: INCONCLUSIVE (support below the pre-registered minimum)

## flickr25k

scope: {'trainer_opt_rows': 4500, 'decoder_fit_rows': 4500, 'identical': True}; held-out classes U 8 / S 185 / mixed 153 / no element 154

| seed | joint recovery U: ON / OFF | ON − OFF on U [95 % CI] | joint recovery S: ON / OFF | element-matched U − S: primary (n) / scene (n) |
|---|---|---|---|---|
| 42 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.627 / 0.589 | — (0) / — (0) |
| 43 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.670 / 0.557 | — (0) / — (0) |
| 44 | 0.000 / 0.000 | +0.000 [+0.000, +0.000] | 0.654 / 0.611 | — (0) / — (0) |

Pre-registered reading: INCONCLUSIVE (support below the pre-registered minimum)

