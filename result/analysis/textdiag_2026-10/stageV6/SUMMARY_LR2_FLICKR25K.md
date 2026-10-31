# Addendum LR2 — FLICKR25K N9: cosine LR horizon 20 vs 60

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. LR at the last epoch: horizon 60 9.46e-04, horizon 20 5.82e-04, horizon 10 (LR1) 3.42e-05 (max 1e-3).

| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|
| 42 | 0.750 / 0.754 | 0.562 / 0.558 | 0.031 / 0.037 | 0.858 / 0.871 | +0.443 / +0.481 | +0.476 / +0.404 / +0.460 / +0.433 | +0.834 / +0.296 / +0.300 / +0.494 |
| 43 | 0.740 / 0.751 | 0.584 / 0.591 | 0.031 / 0.028 | 0.867 / 0.844 | +0.401 / +0.459 | +0.553 / +0.167 / +0.435 / +0.450 | +0.580 / +0.228 / +0.458 / +0.571 |
| 44 | 0.746 / 0.739 | 0.574 / 0.574 | 0.044 / 0.044 | 0.856 / 0.852 | +0.449 / +0.562 | +0.531 / +0.333 / +0.537 / +0.396 | +0.819 / +0.412 / +0.492 / +0.526 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.686, 0.57, 0.654]; P3 {42: True, 43: True, 44: True} → hold
- Δ mAP@R -0.0028 (≥ −.008) True; Δ S4 -0.069 (≥ 0) False; Δ unique -0.001 (≥ −.05) True; Δ slot cos +0.004 (≤ +.05) True; Δ R per axis -0.224 / -0.011 / +0.061 / -0.104 (≥ −0.050) False
- reported: Δ dead -0.001; Δ axis-exclusive R -0.257 / -0.046 / +0.068 / -0.086
- dataset passes: **False**

Three horizons, 3-seed means (descriptive; horizon 10 = LR1 arm):

| reading | h60 (base) | h20 (LR2) | h10 (LR1) |
|---|---|---|---|
| mAP | 0.748 | 0.745 | 0.756 |
| codon_S4 | 0.501 | 0.431 | 0.415 |
| unique | 0.574 | 0.573 | 0.528 |
| cos | 0.856 | 0.860 | 0.883 |
| dead | 0.036 | 0.035 | 0.055 |
| codon_R_C_primary_object | 0.744 | 0.520 | 0.680 |
| codon_R_C_condition | 0.312 | 0.301 | 0.225 |
| codon_R_C_action | 0.417 | 0.477 | 0.383 |
| codon_R_C_scene_type | 0.530 | 0.427 | 0.373 |
