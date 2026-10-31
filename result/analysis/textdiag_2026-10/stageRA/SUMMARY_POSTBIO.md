# Addendum PB — interpretability of the bio-projected DNA (v6 base finals, deployed codes, codon level)

pre = raw bases (all earlier readings); BIO = current DP projection (the evaluator's); BIOG = same constraints and edit count, ties to the global slot.
Seed means (42-44); own / other-slot lift / R on all pairs; descriptive, no test.

## coco

| reading | pre | BIO (current DP) | BIOG (global-first) |
|---|---|---|---|
| codon S4 | 0.553 | 0.472 | 0.555 |
| C_primary_object own / other / R | 5.15 / 2.21 / +0.837 | 5.40 / 2.17 / +0.909 | 5.28 / 2.21 / +0.866 |
| C_other_object own / other / R | 3.33 / 2.31 / +0.355 | 3.16 / 2.23 / +0.342 | 3.37 / 2.28 / +0.375 |
| C_action own / other / R | 3.59 / 3.14 / +0.117 | 3.29 / 3.14 / +0.038 | 3.70 / 3.14 / +0.153 |
| C_scene_type own / other / R | 5.26 / 2.11 / +0.904 | 4.06 / 2.22 / +0.600 | 4.97 / 2.16 / +0.828 |
| local codons changed (slots 1-4) | 0 | 0.044 / 0.053 / 0.137 / 0.280 | 0.012 / 0.022 / 0.051 / 0.074 |
| mean bases edited (of 15) | 0 | 0.598 | 0.598 |

## nus

| reading | pre | BIO (current DP) | BIOG (global-first) |
|---|---|---|---|
| codon S4 | 0.723 | 0.667 | 0.722 |
| C_primary_object own / other / R | 6.72 / 3.23 / +0.721 | 6.44 / 3.15 / +0.711 | 6.71 / 3.19 / +0.734 |
| C_condition own / other / R | 3.32 / 1.53 / +0.780 | 3.25 / 1.49 / +0.783 | 3.28 / 1.51 / +0.775 |
| C_action own / other / R | 7.87 / 3.71 / +0.753 | 7.26 / 3.66 / +0.680 | 7.84 / 3.68 / +0.756 |
| C_scene_type own / other / R | 5.49 / 2.90 / +0.637 | 4.68 / 2.84 / +0.494 | 5.34 / 2.85 / +0.625 |
| local codons changed (slots 1-4) | 0 | 0.037 / 0.049 / 0.122 / 0.250 | 0.003 / 0.033 / 0.037 / 0.051 |
| mean bases edited (of 15) | 0 | 0.509 | 0.509 |

## flickr25k

| reading | pre | BIO (current DP) | BIOG (global-first) |
|---|---|---|---|
| codon S4 | 0.501 | 0.443 | 0.480 |
| C_primary_object own / other / R | 5.40 / 2.56 / +0.744 | 5.24 / 2.53 / +0.727 | 5.41 / 2.61 / +0.728 |
| C_condition own / other / R | 2.48 / 1.81 / +0.312 | 2.39 / 1.74 / +0.312 | 2.39 / 1.80 / +0.277 |
| C_action own / other / R | 4.96 / 3.26 / +0.417 | 4.78 / 3.24 / +0.386 | 4.97 / 3.30 / +0.408 |
| C_scene_type own / other / R | 3.58 / 2.10 / +0.530 | 2.96 / 2.08 / +0.347 | 3.50 / 2.11 / +0.509 |
| local codons changed (slots 1-4) | 0 | 0.067 / 0.066 / 0.111 / 0.279 | 0.002 / 0.052 / 0.034 / 0.063 |
| mean bases edited (of 15) | 0 | 0.584 | 0.584 |

