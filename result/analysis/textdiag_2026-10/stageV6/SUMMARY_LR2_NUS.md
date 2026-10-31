# Addendum LR2 — NUS N9: cosine LR horizon 20 vs 60

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. LR at the last epoch: horizon 60 9.46e-04, horizon 20 5.82e-04, horizon 10 (LR1) 3.42e-05 (max 1e-3).

| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|
| 42 | 0.696 / 0.701 | 0.562 / 0.566 | 0.000 / 0.003 | 0.697 / 0.689 | +0.680 / +0.704 | +0.819 / +0.715 / +0.448 / +0.738 | +0.718 / +0.822 / +0.695 / +0.579 |
| 43 | 0.708 / 0.706 | 0.550 / 0.561 | 0.000 / 0.000 | 0.699 / 0.684 | +0.675 / +0.799 | +0.697 / +0.708 / +0.528 / +0.768 | +0.906 / +0.788 / +0.870 / +0.631 |
| 44 | 0.712 / 0.700 | 0.553 / 0.558 | 0.006 / 0.006 | 0.702 / 0.706 | +0.681 / +0.666 | +0.810 / +0.818 / +0.399 / +0.699 | +0.540 / +0.729 / +0.693 / +0.702 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.728, 0.834, 0.781]; P3 {42: True, 43: True, 44: True} → hold
- Δ mAP@R +0.0029 (≥ −.008) True; Δ S4 -0.044 (≥ 0) False; Δ unique -0.007 (≥ −.05) True; Δ slot cos +0.006 (≤ +.05) True; Δ R per axis +0.054 / -0.033 / -0.294 / +0.097 (≥ −0.075) False
- reported: Δ dead -0.001; Δ axis-exclusive R -0.010 / -0.047 / -0.306 / +0.054
- dataset passes: **False**

Three horizons, 3-seed means (descriptive; horizon 10 = LR1 arm):

| reading | h60 (base) | h20 (LR2) | h10 (LR1) |
|---|---|---|---|
| mAP | 0.702 | 0.705 | 0.708 |
| codon_S4 | 0.723 | 0.679 | 0.659 |
| unique | 0.562 | 0.555 | 0.541 |
| cos | 0.693 | 0.699 | 0.730 |
| dead | 0.003 | 0.002 | 0.005 |
| codon_R_C_primary_object | 0.721 | 0.775 | 0.729 |
| codon_R_C_condition | 0.780 | 0.747 | 0.783 |
| codon_R_C_action | 0.753 | 0.458 | 0.480 |
| codon_R_C_scene_type | 0.637 | 0.735 | 0.644 |
