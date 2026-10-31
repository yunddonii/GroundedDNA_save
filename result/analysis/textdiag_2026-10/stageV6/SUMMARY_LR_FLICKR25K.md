# Addendum LR1 — FLICKR25K N9: cosine LR horizon N+1 (10) vs 60

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. LR at the last epoch: horizon 60 9.46e-04, horizon 10 3.42e-05 (max 1e-3).

| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|
| 42 | 0.755 / 0.754 | 0.512 / 0.558 | 0.053 / 0.037 | 0.883 / 0.871 | +0.446 / +0.481 | +0.760 / +0.229 / +0.460 / +0.336 | +0.834 / +0.296 / +0.300 / +0.494 |
| 43 | 0.764 / 0.751 | 0.534 / 0.591 | 0.053 / 0.028 | 0.884 / 0.844 | +0.360 / +0.459 | +0.548 / +0.162 / +0.328 / +0.404 | +0.580 / +0.228 / +0.458 / +0.571 |
| 44 | 0.748 / 0.739 | 0.538 / 0.574 | 0.059 / 0.044 | 0.883 / 0.852 | +0.440 / +0.562 | +0.733 / +0.285 / +0.362 / +0.381 | +0.819 / +0.412 / +0.492 / +0.526 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.97, 0.566, 0.856]; P3 {42: True, 43: True, 44: True} → hold
- Δ mAP@R +0.0079 (≥ −.008) True; Δ S4 -0.085 (≥ 0) False; Δ unique -0.046 (≥ −.05) True; Δ slot cos +0.028 (≤ +.05) True; Δ R per axis -0.064 / -0.087 / -0.033 / -0.157 (≥ −0.050) False
- reported: Δ dead +0.019; Δ axis-exclusive R -0.095 / -0.126 / -0.062 / -0.172
- dataset passes: **False**

