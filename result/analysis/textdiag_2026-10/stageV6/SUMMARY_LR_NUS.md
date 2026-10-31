# Addendum LR1 — NUS N9: cosine LR horizon N+1 (10) vs 60

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. LR at the last epoch: horizon 60 9.46e-04, horizon 10 3.42e-05 (max 1e-3).

| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|
| 42 | 0.708 / 0.701 | 0.544 / 0.566 | 0.003 / 0.003 | 0.728 / 0.689 | +0.672 / +0.704 | +0.542 / +0.798 / +0.713 / +0.636 | +0.718 / +0.822 / +0.695 / +0.579 |
| 43 | 0.713 / 0.706 | 0.544 / 0.561 | 0.003 / 0.000 | 0.727 / 0.684 | +0.706 / +0.799 | +0.788 / +0.853 / +0.610 / +0.573 | +0.906 / +0.788 / +0.870 / +0.631 |
| 44 | 0.703 / 0.700 | 0.535 / 0.558 | 0.009 / 0.006 | 0.737 / 0.706 | +0.598 / +0.666 | +0.855 / +0.697 / +0.115 / +0.723 | +0.540 / +0.729 / +0.693 / +0.702 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.452, 0.926, 0.826]; P3 {42: True, 43: True, 44: True} → hold
- Δ mAP@R +0.0058 (≥ −.008) True; Δ S4 -0.064 (≥ 0) False; Δ unique -0.021 (≥ −.05) True; Δ slot cos +0.037 (≤ +.05) True; Δ R per axis +0.007 / +0.003 / -0.273 / +0.006 (≥ −0.075) False
- reported: Δ dead +0.002; Δ axis-exclusive R -0.080 / -0.041 / -0.247 / -0.027
- dataset passes: **False**

