# Addendum PDN — NUS N9: base + S vs the v6 recipe (tag rp_z_n9)

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. Rule fixed in addendum PDN (axis guard rule (b)).

## N9 (V6fK64apG0PSS_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.624 / 0.634 | 0.582 → 0.626 / 0.582 → 0.689 | 0.502 / 0.517 | 0.498 | +0.716 / +0.704 | +0.823 / +0.792 / +0.595 / +0.654 | +0.718 / +0.822 / +0.695 / +0.579 | 0.703 / 0.701 | 0.584 / 0.566 |
| 43 | 0.626 / 0.645 | 0.573 → 0.615 / 0.573 → 0.684 | 0.493 / 0.506 | 0.498 | +0.753 / +0.799 | +0.707 / +0.669 / +0.912 / +0.725 | +0.906 / +0.788 / +0.870 / +0.631 | 0.709 / 0.706 | 0.576 / 0.561 |
| 44 | 0.619 / 0.630 | 0.590 → 0.638 / 0.590 → 0.706 | 0.497 / 0.506 | 0.498 | +0.691 / +0.666 | +0.596 / +0.728 / +0.726 / +0.713 | +0.540 / +0.729 / +0.693 / +0.702 | 0.706 / 0.700 | 0.572 / 0.558 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.732, 0.845, 0.567]; P3 {42: True, 43: True, 44: True} → hold

## Rule (nus, both lengths pooled)

- mechanism: mean Δ train/deploy codeword agreement -0.0132 (> 0): False
- claim: mean Δ codon S4 -0.003 (≥ 0): False; P1 + P2 + P3 at both lengths: True
- guards: Δ mAP@R +0.0038 (≥ −.008) True; Δ unique +0.016 (≥ −.05) True; Δ slot cos -0.067 (≤ +.05) True; Δ R per axis -0.012 / -0.050 / -0.009 / +0.060 (≥ −0.075) True; complete True
- per-seed Δ R primary / condition / action / scene: +0.105 / -0.030 / -0.100 / +0.075 ; -0.199 / -0.119 / +0.041 / +0.094 ; +0.057 / -0.001 / +0.033 / +0.011
- anchor recipe B0 val mAP@R 0.7255; arm mean 0.7060; arm − B0 -0.0195 (reported; role per the user's decision)
- **NOT carried forward**

