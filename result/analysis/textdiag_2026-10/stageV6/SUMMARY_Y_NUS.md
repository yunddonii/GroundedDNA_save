# Addendum Y — NUS: D1 + D2 (student-routed scheduled sampling) vs the v6 recipe on the filled cache

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. Rule fixed in addendum Y.

## N9 (V6fK64apG0PSD_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | student-routed frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.866 / 0.634 | 0.917 → 0.917 / 0.582 → 0.689 | 0.509 / 0.517 | 0.507 | +0.500 / +0.704 | +0.545 / +0.594 / +0.476 / +0.383 | +0.718 / +0.822 / +0.695 / +0.579 | 0.701 / 0.701 | 0.433 / 0.566 |
| 43 | 0.852 / 0.645 | 0.923 → 0.923 / 0.573 → 0.684 | 0.496 / 0.506 | 0.501 | +0.377 / +0.799 | +0.423 / +0.501 / +0.104 / +0.480 | +0.906 / +0.788 / +0.870 / +0.631 | 0.706 / 0.706 | 0.434 / 0.561 |
| 44 | 0.858 / 0.630 | 0.916 → 0.921 / 0.590 → 0.706 | 0.507 / 0.506 | 0.491 | +0.461 / +0.666 | +0.253 / +0.469 / +0.625 / +0.495 | +0.540 / +0.729 / +0.693 / +0.702 | 0.713 / 0.700 | 0.426 / 0.558 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.455, 0.56, 0.224]; P3 {42: True, 43: True, 44: True} → hold

## N14 (V6fK64apG0PSD_N14 vs V6fK64apG0PS_N14)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | student-routed frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.872 / 0.661 | 0.917 → 0.916 / 0.587 → 0.689 | 0.525 / 0.527 | 0.498 | +0.428 / +0.724 | +0.311 / +0.686 / +0.263 / +0.454 | +0.848 / +0.701 / +0.485 / +0.864 | 0.712 / 0.688 | 0.427 / 0.563 |
| 43 | 0.867 / 0.631 | 0.918 → 0.920 / 0.557 → 0.670 | 0.516 / 0.518 | 0.499 | +0.491 / +0.632 | +0.650 / +0.683 / +0.178 / +0.452 | +0.678 / +0.649 / +0.503 / +0.699 | 0.700 / 0.684 | 0.421 / 0.572 |
| 44 | 0.871 / 0.642 | 0.917 → 0.915 / 0.580 → 0.689 | 0.521 / 0.520 | 0.497 | +0.469 / +0.567 | +0.221 / +0.558 / +0.597 / +0.502 | +0.589 / +0.610 / +0.425 / +0.641 | 0.719 / 0.696 | 0.419 / 0.554 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.299, 0.565, 0.087]; P3 {42: True, 43: True, 44: True} → FAIL

## Rule (nus, both lengths pooled)

- mechanism: mean Δ train/deploy codeword agreement +0.2239 (> 0): True
- claim: mean Δ codon S4 -0.228 (≥ 0): False; P1 + P2 + P3 at both lengths: False
- guards: Δ mAP@R +0.0127 (≥ −.008) True; Δ unique -0.136 (≥ −.05) False; Δ slot cos +0.231 (≤ +.05) False; Δ R per axis -0.313 / -0.135 / -0.238 / -0.225 (≥ −0.075) False
- dataset passes: **False**

