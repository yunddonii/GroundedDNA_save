# Collision decomposition — image-only validation DB (opt_train rows), seed means

U_K = distinct 5-codeword tuples, U_R = distinct RAW 15-base DNA, U_B = distinct global-first DNA. Shares = each step's lost codes / (N - U_B).
pair = sum n_c (n_c - 1) / (N (N - 1)); unrelated = collision rate among pairs sharing no dataset label (labels evaluation only). No test.

| dataset | setting | N | U_K / N | U_R / N | U_B / N | share: tuple / codon head / projection | pair collision K / R / B | singleton B | largest bucket B | unrelated-pair collision B | codewords used / codons used per local slot |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coco | base (3 seeds) | 9000 | 0.546 | 0.504 | 0.491 | 0.89 / 0.08 / 0.03 | 1.10e-03 / 1.23e-03 / 1.26e-03 | 0.369 | 94 | 6.72e-05 | 64/52 ; 64/50 ; 64/36 ; 64/48 |
| coco | T10W15 (3 seeds) | 9000 | 0.505 | 0.467 | 0.459 | 0.91 / 0.07 / 0.02 | 1.31e-03 / 1.53e-03 / 1.58e-03 | 0.348 | 106 | 1.09e-04 | 64/51 ; 64/50 ; 64/39 ; 64/50 |
| nus | base (3 seeds) | 9450 | 0.612 | 0.562 | 0.546 | 0.86 / 0.11 / 0.03 | 7.87e-04 / 1.07e-03 / 1.13e-03 | 0.432 | 133 | 1.86e-04 | 64/45 ; 63/35 ; 64/41 ; 64/43 |
| flickr25k | base (3 seeds) | 4500 | 0.647 | 0.574 | 0.560 | 0.80 / 0.17 / 0.03 | 1.21e-03 / 1.81e-03 / 1.86e-03 | 0.451 | 79 | 1.61e-04 | 62/43 ; 60/30 ; 60/35 ; 62/38 |
| coco | hq (3 seeds) | 9000 | 0.502 | 0.443 | 0.435 | 0.88 / 0.10 / 0.01 | 1.88e-03 / 2.58e-03 / 2.63e-03 | 0.341 | 138 | 1.58e-04 | 64/45 ; 64/42 ; 64/38 ; 64/41 |
| coco | hq0 (3 seeds) | 9000 | 0.440 | 0.389 | 0.380 | 0.90 / 0.08 / 0.01 | 2.15e-03 / 2.84e-03 / 2.90e-03 | 0.283 | 139 | 1.75e-04 | 64/44 ; 64/44 ; 64/36 ; 64/39 |
| nus | hq (3 seeds) | 9450 | 0.622 | 0.543 | 0.527 | 0.80 / 0.17 / 0.03 | 8.24e-04 / 1.12e-03 / 1.18e-03 | 0.413 | 116 | 2.01e-04 | 64/44 ; 64/30 ; 64/34 ; 64/40 |
| nus | hq0 (3 seeds) | 9450 | 0.567 | 0.504 | 0.488 | 0.85 / 0.12 / 0.03 | 1.07e-03 / 1.39e-03 / 1.47e-03 | 0.380 | 120 | 2.65e-04 | 64/43 ; 63/33 ; 64/36 ; 64/39 |
| flickr25k | hq (3 seeds) | 4500 | 0.671 | 0.568 | 0.553 | 0.74 / 0.23 / 0.03 | 1.13e-03 / 1.78e-03 / 1.84e-03 | 0.445 | 81 | 1.54e-04 | 64/37 ; 62/26 ; 62/33 ; 63/35 |
| flickr25k | hq0 (3 seeds) | 4500 | 0.636 | 0.539 | 0.524 | 0.77 / 0.20 / 0.03 | 1.24e-03 / 2.01e-03 / 2.08e-03 | 0.415 | 79 | 1.88e-04 | 64/37 ; 63/25 ; 63/34 ; 63/37 |
