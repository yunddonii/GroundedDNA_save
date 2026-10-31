# Addendum Z — FLICKR25K: D3 (selective plan distillation, keep the lowest-KL half) vs the v6 recipe on the filled cache

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. Rule fixed in addendum Z (= addendum Y).

## N4 (V6fK64apG0PSS_N4 vs V6fK64apG0PS_N4)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.634 / 0.646 | 0.748 → 0.826 / 0.748 → 0.887 | 0.401 / 0.412 | 0.498 | +0.447 / +0.423 | +0.493 / +0.132 / +0.636 / +0.528 | +0.507 / +0.140 / +0.618 / +0.428 | 0.755 / 0.750 | 0.548 / 0.520 |
| 43 | 0.661 / 0.675 | 0.766 → 0.836 / 0.766 → 0.892 | 0.395 / 0.408 | 0.498 | +0.414 / +0.406 | +0.633 / +0.110 / +0.368 / +0.546 | +0.627 / +0.110 / +0.374 / +0.511 | 0.764 / 0.762 | 0.545 / 0.519 |
| 44 | 0.650 / 0.675 | 0.752 → 0.831 / 0.752 → 0.882 | 0.404 / 0.410 | 0.498 | +0.456 / +0.467 | +0.493 / +0.329 / +0.483 / +0.520 | +0.590 / +0.389 / +0.428 / +0.462 | 0.752 / 0.753 | 0.576 / 0.539 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.512, 0.81, 0.521]; P3 {42: True, 43: True, 44: True} → hold

## N9 (V6fK64apG0PSS_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.637 / 0.653 | 0.723 → 0.799 / 0.723 → 0.871 | 0.425 / 0.440 | 0.498 | +0.540 / +0.481 | +0.926 / +0.296 / +0.357 / +0.581 | +0.834 / +0.296 / +0.300 / +0.494 | 0.756 / 0.754 | 0.600 / 0.558 |
| 43 | 0.655 / 0.686 | 0.732 → 0.784 / 0.732 → 0.844 | 0.434 / 0.448 | 0.498 | +0.523 / +0.459 | +0.724 / +0.219 / +0.472 / +0.677 | +0.580 / +0.228 / +0.458 / +0.571 | 0.749 / 0.751 | 0.621 / 0.591 |
| 44 | 0.663 / 0.683 | 0.733 → 0.777 / 0.733 → 0.852 | 0.425 / 0.437 | 0.498 | +0.580 / +0.562 | +0.830 / +0.391 / +0.543 / +0.554 | +0.819 / +0.412 / +0.492 / +0.526 | 0.744 / 0.739 | 0.607 / 0.574 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [1.136, 0.741, 0.953]; P3 {42: True, 43: True, 44: True} → hold

## Rule (flickr25k, both lengths pooled)

- mechanism: mean Δ train/deploy codeword agreement -0.0195 (> 0): False
- claim: mean Δ codon S4 +0.027 (≥ 0): True; P1 + P2 + P3 at both lengths: True
- guards: Δ mAP@R +0.0018 (≥ −.008) True; Δ unique +0.033 (≥ −.05) True; Δ slot cos -0.063 (≤ +.05) True; Δ R per axis +0.024 / -0.016 / +0.032 / +0.069 (≥ −0.050) True
- dataset passes: **False**

