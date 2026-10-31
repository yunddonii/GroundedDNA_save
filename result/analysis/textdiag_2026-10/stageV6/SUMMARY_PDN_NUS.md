# Addendum PDN — NUS N9: base + PDT vs the v6 recipe (tag pdn)

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. Rule fixed in addendum PDN (axis guard rule (b)).

## N9 (V6fK64apG0PSPDT_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.770 / 0.634 | 0.718 → 0.749 / 0.582 → 0.689 | 0.564 / 0.517 | — | +0.692 / +0.704 | +0.773 / +0.682 / +0.664 / +0.648 | +0.718 / +0.822 / +0.695 / +0.579 | 0.717 / 0.701 | 0.522 / 0.566 |
| 43 | 0.757 / 0.645 | 0.713 → 0.743 / 0.573 → 0.684 | 0.560 / 0.506 | — | +0.682 / +0.799 | +0.553 / +0.682 / +0.769 / +0.722 | +0.906 / +0.788 / +0.870 / +0.631 | 0.702 / 0.706 | 0.544 / 0.561 |
| 44 | 0.749 / 0.630 | 0.717 → 0.740 / 0.590 → 0.706 | 0.566 / 0.506 | — | +0.654 / +0.666 | +0.825 / +0.779 / +0.402 / +0.609 | +0.540 / +0.729 / +0.693 / +0.702 | 0.712 / 0.700 | 0.510 / 0.558 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.682, 0.691, 0.796]; P3 {42: True, 43: True, 44: True} → hold

## Rule (nus, N9)

- mechanism: mean Δ train/deploy codeword agreement +0.1224 (> 0): True
- claim: mean Δ codon S4 -0.047 (≥ 0): False; P1 + P2 + P3 (N9): True
- guards: Δ mAP@R +0.0084 (≥ −.008) True; Δ unique -0.037 (≥ −.05) True; Δ slot cos +0.051 (≤ +.05) False; Δ R per axis -0.004 / -0.066 / -0.141 / +0.022 (rule (b): fails if >= 2 of 3 seeds < −0.075; seeds below per axis 1 / 2 / 2 / 1 False; complete True
- per-seed Δ R primary / condition / action / scene: +0.055 / -0.140 / -0.030 / +0.069 ; -0.353 / -0.107 / -0.101 / +0.091 ; +0.285 / +0.050 / -0.291 / -0.093
- anchor recipe B0 val mAP@R 0.7255; arm mean 0.7106; arm − B0 -0.0149 (reported; role per the user's decision)
- **NOT carried forward**

