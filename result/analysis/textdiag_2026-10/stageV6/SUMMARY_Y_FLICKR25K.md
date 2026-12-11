# Addendum Y — FLICKR25K: D1 + D2 (student-routed scheduled sampling) vs the v6 recipe on the filled cache

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. Rule fixed in addendum Y.

## N4 (V6fK64apG0PSD_N4 vs V6fK64apG0PS_N4)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | student-routed frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.838 / 0.646 | 0.903 → 0.927 / 0.748 → 0.887 | 0.452 / 0.412 | 0.489 | +0.331 / +0.423 | +0.702 / +0.155 / +0.191 / +0.278 | +0.507 / +0.140 / +0.618 / +0.428 | 0.760 / 0.750 | 0.477 / 0.520 |
| 43 | 0.838 / 0.675 | 0.901 → 0.925 / 0.766 → 0.892 | 0.451 / 0.408 | 0.513 | +0.352 / +0.406 | +0.447 / +0.128 / +0.401 / +0.433 | +0.627 / +0.110 / +0.374 / +0.511 | 0.763 / 0.762 | 0.472 / 0.519 |
| 44 | 0.819 / 0.675 | 0.898 → 0.926 / 0.752 → 0.882 | 0.452 / 0.410 | 0.496 | +0.434 / +0.467 | +0.884 / +0.263 / +0.300 / +0.289 | +0.590 / +0.389 / +0.428 / +0.462 | 0.750 / 0.753 | 0.489 / 0.539 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.72, 0.623, 0.912]; P3 {42: True, 43: True, 44: True} → hold

## N9 (V6fK64apG0PSD_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | student-routed frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.845 / 0.653 | 0.909 → 0.925 / 0.723 → 0.871 | 0.461 / 0.440 | 0.486 | +0.388 / +0.481 | +0.569 / +0.230 / +0.319 / +0.432 | +0.834 / +0.296 / +0.300 / +0.494 | 0.755 / 0.754 | 0.509 / 0.558 |
| 43 | 0.838 / 0.686 | 0.911 → 0.919 / 0.732 → 0.844 | 0.477 / 0.448 | 0.502 | +0.386 / +0.459 | +0.695 / +0.171 / +0.279 / +0.398 | +0.580 / +0.228 / +0.458 / +0.571 | 0.755 / 0.751 | 0.532 / 0.591 |
| 44 | 0.836 / 0.683 | 0.910 → 0.921 / 0.733 → 0.852 | 0.470 / 0.437 | 0.486 | +0.408 / +0.562 | +0.598 / +0.267 / +0.382 / +0.385 | +0.819 / +0.412 / +0.492 / +0.526 | 0.754 / 0.739 | 0.507 / 0.574 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.779, 0.713, 0.72]; P3 {42: True, 43: True, 44: True} → hold

## Rule (flickr25k, both lengths pooled)

- mechanism: mean Δ train/deploy codeword agreement +0.1658 (> 0): True
- claim: mean Δ codon S4 -0.083 (≥ 0): False; P1 + P2 + P3 at both lengths: True
- guards: Δ mAP@R +0.0049 (≥ −.008) True; Δ unique -0.052 (≥ −.05) False; Δ slot cos +0.052 (≤ +.05) False; Δ R per axis -0.010 / -0.060 / -0.133 / -0.130 (≥ −0.050) False
- dataset passes: **False**

