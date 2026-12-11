# Addendum GATE — G4a / G4b / G7 (v6 base, global-first DNA, validation, seed means)

Decoding AP: mean over held-out queries with a positive word in the train vocabulary (own refit per variant). Pair readings (own lift,
P(share | same codon), lift at distance 1): all held-out pairs of the gstrat rows. Tables use no validation data. Descriptive, no test.

## coco (axes primary_object / other_object / action / scene_type)

| variant | val mAP@R | unique | decoding AP | own lift | P(share | same codon) | lift d=1 | S4 |
|---|---|---|---|---|---|---|---|
| CURRENT | 0.5935 | 0.491 | 0.560 / 0.660 / 0.569 / 0.587 | 5.28 / 3.37 / 3.70 / 4.97 | 0.213 / 0.079 / 0.059 / 0.368 | 1.64 / 1.21 / 1.56 / 1.98 | 0.555 |
| REPAIR-all | 0.5801 | 0.537 | 0.574 / 0.659 / 0.578 / 0.595 | 5.24 / 3.20 / 4.15 / 5.53 | 0.212 / 0.075 / 0.066 / 0.409 | 1.36 / 1.16 / 1.56 / 1.63 | 0.445 |
| GEOM-all | 0.5858 | 0.538 | 0.575 / 0.658 / 0.582 / 0.591 | 5.25 / 3.06 / 4.23 / 5.30 | 0.212 / 0.071 / 0.067 / 0.392 | 1.59 / 1.31 / 1.74 / 1.81 | 0.435 |
| GEOM-global | 0.5923 | 0.493 | 0.560 / 0.660 / 0.569 / 0.587 | 5.27 / 3.36 / 3.69 / 4.97 | 0.213 / 0.078 / 0.059 / 0.368 | 1.64 / 1.21 / 1.56 / 1.98 | 0.556 |
| G4a: global codon removed | Δ -0.0262 | | | | | | |

## nus (axes primary_object / condition / action / scene_type)

| variant | val mAP@R | unique | decoding AP | own lift | P(share | same codon) | lift d=1 | S4 |
|---|---|---|---|---|---|---|---|
| CURRENT | 0.6930 | 0.546 | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 | 0.169 / 0.468 / 0.191 / 0.333 | 2.10 / 1.63 / 1.36 / 2.02 | 0.722 |
| REPAIR-all | 0.6586 | 0.600 | 0.448 / 0.752 / 0.642 / 0.531 | 7.07 / 3.16 / 6.09 / 5.69 | 0.178 / 0.451 / 0.148 / 0.355 | 1.58 / 1.44 / 1.78 / 1.57 | 0.489 |
| GEOM-all | 0.6790 | 0.600 | 0.449 / 0.753 / 0.644 / 0.538 | 7.14 / 3.10 / 6.40 / 5.89 | 0.180 / 0.443 / 0.156 / 0.368 | 2.04 / 1.76 / 2.09 / 1.95 | 0.480 |
| GEOM-global | 0.6944 | 0.548 | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 | 0.169 / 0.469 / 0.191 / 0.333 | 2.10 / 1.63 / 1.36 / 2.02 | 0.722 |
| G4a: global codon removed | Δ -0.0108 | | | | | | |

## flickr25k (axes primary_object / condition / action / scene_type)

| variant | val mAP@R | unique | decoding AP | own lift | P(share | same codon) | lift d=1 | S4 |
|---|---|---|---|---|---|---|---|
| CURRENT | 0.7382 | 0.560 | 0.413 / 0.686 / 0.526 / 0.524 | 5.41 / 2.39 / 4.97 / 3.50 | 0.155 / 0.212 / 0.082 / 0.146 | 2.12 / 1.65 / 1.74 / 1.59 | 0.480 |
| REPAIR-all | 0.6808 | 0.633 | 0.419 / 0.697 / 0.544 / 0.553 | 5.80 / 2.80 / 5.58 / 4.24 | 0.166 / 0.248 / 0.092 / 0.177 | 1.52 / 1.38 / 1.39 / 1.36 | 0.386 |
| GEOM-all | 0.7069 | 0.629 | 0.420 / 0.698 / 0.543 / 0.544 | 5.86 / 2.82 / 5.47 / 4.24 | 0.168 / 0.251 / 0.090 / 0.177 | 1.74 / 1.61 / 1.68 / 1.54 | 0.383 |
| GEOM-global | 0.7370 | 0.574 | 0.415 / 0.685 / 0.527 / 0.524 | 5.40 / 2.42 / 4.98 / 3.50 | 0.155 / 0.215 / 0.082 / 0.146 | 2.12 / 1.63 / 1.74 / 1.59 | 0.486 |
| G4a: global codon removed | Δ -0.0051 | | | | | | |

## Pre-registered readings

- G4a: |Δ mAP@R| < .003 on 0 of 3 datasets -> the global codon carries retrieval information
- G4b: GEOM-global Δ mAP@R >= +.003 on 0 of 3 -> does not support the cb0 direction
- G7 REPAIR-all: mean decoding AP Δ >= .005 on 3 of 3, mean Δ mAP@R -0.0351 -> no
- G7 GEOM-all: mean decoding AP Δ >= .005 on 3 of 3, mean Δ mAP@R -0.0177 -> no

