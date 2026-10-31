# Addendum LR1 — COCO N44: cosine LR horizon N+1 (45) vs 60

Paired by seed; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. LR at the last epoch: horizon 60 1.74e-04, horizon 45 1.12e-05 (max 1e-3).

| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|
| 42 | 0.613 / 0.603 | 0.510 / 0.502 | 0.000 / 0.000 | 0.736 / 0.741 | +0.487 / +0.512 | +0.886 / +0.443 / +0.027 / +0.592 | +0.659 / +0.462 / +0.096 / +0.834 |
| 43 | 0.620 / 0.604 | 0.492 / 0.499 | 0.000 / 0.000 | 0.739 / 0.731 | +0.623 / +0.593 | +0.591 / +0.611 / +0.337 / +0.955 | +0.856 / +0.482 / -0.134 / +1.166 |
| 44 | 0.620 / 0.614 | 0.496 / 0.510 | 0.000 / 0.000 | 0.727 / 0.746 | +0.618 / +0.555 | +0.846 / +0.439 / +0.389 / +0.799 | +0.996 / +0.121 / +0.391 / +0.713 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.591, 0.591, 0.668]; P3 {42: True, 43: True, 44: True} → hold
- Δ mAP@R +0.0107 (≥ −.008) True; Δ S4 +0.023 (≥ 0) True; Δ unique -0.005 (≥ −.05) True; Δ slot cos -0.005 (≤ +.05) True; Δ R per axis -0.063 / +0.142 / +0.134 / -0.122 (≥ −0.090) False
- reported: Δ dead +0.000; Δ axis-exclusive R -0.042 / +0.072 / +0.159 / -0.068
- dataset passes: **False**

