# Addendum Z — NUS: D3 (selective plan distillation, keep the lowest-KL half) vs the v6 recipe on the filled cache

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. Rule fixed in addendum Z (= addendum Y).

## N9 (V6fK64apG0PSS_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.624 / 0.634 | 0.582 → 0.626 / 0.582 → 0.689 | 0.502 / 0.517 | 0.498 | +0.716 / +0.704 | +0.823 / +0.792 / +0.595 / +0.654 | +0.718 / +0.822 / +0.695 / +0.579 | 0.703 / 0.701 | 0.584 / 0.566 |
| 43 | 0.626 / 0.645 | 0.573 → 0.615 / 0.573 → 0.684 | 0.493 / 0.506 | 0.498 | +0.753 / +0.799 | +0.707 / +0.669 / +0.912 / +0.725 | +0.906 / +0.788 / +0.870 / +0.631 | 0.709 / 0.706 | 0.576 / 0.561 |
| 44 | 0.619 / 0.630 | 0.590 → 0.638 / 0.590 → 0.706 | 0.497 / 0.506 | 0.498 | +0.691 / +0.666 | +0.596 / +0.728 / +0.726 / +0.713 | +0.540 / +0.729 / +0.693 / +0.702 | 0.706 / 0.700 | 0.572 / 0.558 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.732, 0.845, 0.567]; P3 {42: True, 43: True, 44: True} → hold

## N14 (V6fK64apG0PSS_N14 vs V6fK64apG0PS_N14)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.642 / 0.661 | 0.587 → 0.628 / 0.587 → 0.689 | 0.511 / 0.527 | 0.498 | +0.748 / +0.724 | +0.981 / +0.740 / +0.381 / +0.891 | +0.848 / +0.701 / +0.485 / +0.864 | 0.690 / 0.688 | 0.572 / 0.563 |
| 43 | 0.622 / 0.631 | 0.557 → 0.598 / 0.557 → 0.670 | 0.498 / 0.518 | 0.498 | +0.704 / +0.632 | +0.767 / +0.610 / +0.667 / +0.771 | +0.678 / +0.649 / +0.503 / +0.699 | 0.688 / 0.684 | 0.593 / 0.572 |
| 44 | 0.631 / 0.642 | 0.580 → 0.621 / 0.580 → 0.689 | 0.506 / 0.520 | 0.498 | +0.592 / +0.567 | +0.783 / +0.585 / +0.339 / +0.662 | +0.589 / +0.610 / +0.425 / +0.641 | 0.699 / 0.696 | 0.568 / 0.554 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.969, 0.682, 0.649]; P3 {42: True, 43: True, 44: True} → hold

## Rule (nus, both lengths pooled)

- mechanism: mean Δ train/deploy codeword agreement -0.0132 (> 0): False
- claim: mean Δ codon S4 +0.019 (≥ 0): True; P1 + P2 + P3 at both lengths: True
- guards: Δ mAP@R +0.0034 (≥ −.008) True; Δ unique +0.015 (≥ −.05) True; Δ slot cos -0.067 (≤ +.05) True; Δ R per axis +0.063 / -0.029 / -0.009 / +0.050 (≥ −0.075) True
- dataset passes: **False**

