# GD-MECHANISM (2026-11-02; seed 42; no training) — CURRENT vs GD200 on a fixed paired-view bank, and the global-codeword room on one batch

Bank: first 512 rows (row order) of opt_train half A (the GD fit half) and of half B; fixed batches of 64; cached aug0 / aug1; final global-first BIOG;
full-DNA NT-Xent tau .3 on hard codes (no gradient). Entropy = global codeword / codon usage over both views (bits; max 6). B was not used by the GD fit;
the parent saw both halves. Part B = CURRENT, first A batch (64 anchors, view 0; positive = view 1), local RAW 12 nt and global head fixed, all 64 active
global codewords enumerated through the head and BIOG. Conditional row cost L_i(k) = NT-Xent row i with every other code fixed at its current BIOG.
Not a joint optimum; no candidate is deployed or retrieval-scored. Descriptive.

## A. Fixed bank

| dataset | half | NT-Xent CURRENT -> GD200 | global view agreement | global codeword entropy (used) | global codon entropy (used) | local view agreement rows (CURRENT / GD200) |
|---|---|---|---|---|---|---|
| coco | A (512 rows) | 2.9083 -> 2.9158 (+0.0075) | 0.789 -> 0.773 | 5.84 (64) -> 5.82 (64) | 5.54 (60) -> 5.52 (61) | 0.506 / 0.506 |
| coco | B (512 rows) | 2.9595 -> 2.9411 (-0.0184) | 0.729 -> 0.768 | 5.84 (64) -> 5.84 (64) | 5.60 (58) -> 5.57 (57) | 0.504 / 0.504 |
| nus | A (512 rows) | 3.1055 -> 3.1019 (-0.0036) | 0.666 -> 0.676 | 5.85 (64) -> 5.82 (64) | 5.61 (59) -> 5.58 (59) | 0.393 / 0.393 |
| nus | B (512 rows) | 3.0467 -> 3.0388 (-0.0079) | 0.682 -> 0.701 | 5.86 (64) -> 5.85 (64) | 5.59 (58) -> 5.56 (58) | 0.471 / 0.469 |
| flickr25k | A (512 rows) | 3.0489 -> 3.0759 (+0.0270) | 0.750 -> 0.709 | 5.83 (63) -> 5.64 (63) | 5.29 (54) -> 5.08 (52) | 0.473 / 0.473 |
| flickr25k | B (512 rows) | 3.0276 -> 3.0491 (+0.0215) | 0.756 -> 0.725 | 5.79 (63) -> 5.61 (62) | 5.28 (56) -> 5.05 (52) | 0.496 / 0.496 |

Global codeword changed by GD200 on bank A (view 0): coco 0.066, nus 0.109, flickr25k 0.289

## B. Global-codeword enumeration on the first A batch (CURRENT)

| dataset | head distinct codons / 64 | current index reproduces current BIOG | distinct final DNA per row (mean / min / max) | valid | candidates: projection moved a local base / local BIOG differs from current | projection s (64 x 64) |
|---|---|---|---|---|---|---|
| coco | 58 | True | 41.7 / 7 / 57 | 1.000 | 0.062 / 0.0017 | 4.2 |
| nus | 55 | True | 44.8 / 7 / 55 | 1.000 | 0.109 / 0.0088 | 3.1 |
| flickr25k | 45 | True | 28.6 / 7 / 45 | 1.000 | 0.172 / 0.0137 | 6.4 |

| dataset | row cost current mean | min-over-k mean | gap mean (min - current) | gap q10 / q50 / q90 | rows improvable > 1e-3 / > .1 | best k == current index | best changes local BIOG | global codon == positive view: current -> best |
|---|---|---|---|---|---|---|---|---|
| coco | 2.906 | 2.878 | -0.029 | -0.069 / +0.000 / +0.000 | 0.172 / 0.094 | 0.516 | 0.000 | 0.797 -> 0.875 |
| nus | 3.045 | 2.977 | -0.068 | -0.248 / +0.000 / +0.000 | 0.250 / 0.188 | 0.500 | 0.000 | 0.719 -> 0.891 |
| flickr25k | 2.955 | 2.916 | -0.039 | -0.172 / +0.000 / +0.000 | 0.266 / 0.156 | 0.328 | 0.000 | 0.734 -> 0.875 |

Runtime per dataset 27-33 s (GPU forward, CPU projection). Nothing trained; no test, terminal or pin access.
