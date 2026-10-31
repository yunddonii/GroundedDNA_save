# Addendum R — CLIP-style text adapters (arm) vs the MLP adapters (base)

Paired by seed; deployed codes, codon level; n = 3, no test. Verdict rule fixed in addendum R.

## nus (S2condK64apG0CA_N9 vs S2condK64apG0_N9; T = 0.15)

| seed | mAP@R arm / base / Δ | S4 arm / base | S_obj arm / base / Δ | R(slot-2 axis) arm / base / Δ | Δ S_obj vs OFF (P2) | unique arm / base | slot cos arm / base |
|---|---|---|---|---|---|---|---|
| 42 | 0.691 / 0.706 / -0.015 | +0.278 / +0.492 | +0.446 / +0.911 / -0.465 | +0.468 / +0.388 / +0.080 | +0.375 | 0.533 / 0.525 | 0.653 / 0.616 |
| 43 | 0.707 / 0.709 / -0.002 | +0.536 / +0.470 | +0.907 / +0.609 / +0.298 | +0.459 / +0.306 / +0.153 | +1.118 | 0.536 / 0.539 | 0.622 / 0.625 |
| 44 | 0.717 / 0.703 / +0.014 | +0.490 / +0.433 | +0.401 / +0.636 / -0.235 | +0.628 / +0.598 / +0.029 | +0.322 | 0.536 / 0.539 | 0.608 / 0.634 |

- (a) P1 arm {42: True, 43: True, 44: True}; P2 arm Δ vs OFF [0.375, 1.118, 0.322] → holds
- (b) mean Δ mAP@R -0.0007 → not worse
- (c) mean Δ S_obj -0.134, mean Δ R(slot 2) +0.088 (−T/2 = -0.075) → worse
- per-axis R arm / base: C_activity_or_relation +0.312 / +0.196; C_condition +0.518 / +0.431; C_primary_object +0.585 / +0.719; C_scene_type +0.325 / +0.515
- final training values arm / base (seed means): text_hash_ntxent_add 2.643 / 2.518; xmodal_commit 1.274 / 1.688; text_code_kl 0.988 / 0.894; anchor_distill 0.566 / 0.603; plan_distill 0.788 / 0.784

- decoding own slot arm / base (primary, slot 2, activity, scene): 0.480 / 0.467, 0.726 / 0.712, 0.435 / 0.427, 0.469 / 0.484

## flickr25k (S2condK64apG0CA_N9 vs S2condK64apG0_N9; T = 0.1)

| seed | mAP@R arm / base / Δ | S4 arm / base | S_obj arm / base / Δ | R(slot-2 axis) arm / base / Δ | Δ S_obj vs OFF (P2) | unique arm / base | slot cos arm / base |
|---|---|---|---|---|---|---|---|
| 42 | 0.745 / 0.734 / +0.011 | +0.263 / +0.193 | +0.688 / +0.589 / +0.099 | +0.183 / +0.213 / -0.030 | +0.853 | 0.615 / 0.589 | 0.755 / 0.838 |
| 43 | 0.753 / 0.744 / +0.009 | +0.351 / +0.258 | +0.689 / +0.601 / +0.088 | +0.367 / +0.334 / +0.033 | +0.702 | 0.604 / 0.597 | 0.752 / 0.811 |
| 44 | 0.755 / 0.742 / +0.013 | +0.336 / +0.272 | +0.866 / +0.389 / +0.477 | +0.242 / +0.253 / -0.011 | +0.981 | 0.606 / 0.593 | 0.770 / 0.828 |

- (a) P1 arm {42: True, 43: True, 44: True}; P2 arm Δ vs OFF [0.853, 0.702, 0.981] → holds
- (b) mean Δ mAP@R +0.0108 → not worse
- (c) mean Δ S_obj +0.221, mean Δ R(slot 2) -0.003 (−T/2 = -0.050) → not worse
- per-axis R arm / base: C_activity_or_relation +0.058 / -0.065; C_condition +0.264 / +0.266; C_primary_object +0.748 / +0.526; C_scene_type +0.197 / +0.236
- final training values arm / base (seed means): text_hash_ntxent_add 2.876 / 2.643; xmodal_commit 1.086 / 2.688; text_code_kl 1.006 / 0.776; anchor_distill 0.567 / 0.588; plan_distill 0.637 / 0.510

- decoding own slot arm / base (primary, slot 2, activity, scene): 0.495 / 0.521, 0.658 / 0.653, 0.358 / 0.352, 0.393 / 0.403

## coco (S2listK64apG0CA_N44 vs S2listK64apG0_N44; T = 0.18)

| seed | mAP@R arm / base / Δ | S4 arm / base | S_obj arm / base / Δ | R(slot-2 axis) arm / base / Δ | Δ S_obj vs OFF (P2) | unique arm / base | slot cos arm / base |
|---|---|---|---|---|---|---|---|
| 42 | 0.621 / 0.621 / +0.000 | +0.235 / +0.165 | +0.277 / +0.206 / +0.071 | +0.010 / -0.102 / +0.112 | +0.262 | 0.412 / 0.415 | 0.715 / 0.694 |
| 43 | 0.619 / 0.602 / +0.016 | +0.240 / +0.213 | +0.450 / +0.298 / +0.152 | +0.305 / +0.244 / +0.061 | +0.438 | 0.410 / 0.409 | 0.719 / 0.704 |
| 44 | 0.622 / 0.622 / +0.000 | +0.287 / +0.244 | +0.406 / +0.311 / +0.095 | +0.177 / +0.102 / +0.076 | +0.410 | 0.411 / 0.415 | 0.710 / 0.703 |

- (a) P1 arm {42: True, 43: True, 44: True}; P2 arm Δ vs OFF [0.262, 0.438, 0.41] → holds
- (b) mean Δ mAP@R +0.0057 → not worse
- (c) mean Δ S_obj +0.106, mean Δ R(slot 2) +0.083 (−T/2 = -0.090) → not worse
- per-axis R arm / base: C_activity_or_relation +0.089 / -0.031; C_other_things +0.164 / +0.081; C_primary_object +0.591 / +0.462; C_scene_type +0.171 / +0.317
- final training values arm / base (seed means): text_hash_ntxent_add 1.624 / 1.412; xmodal_commit 0.945 / 0.837; text_code_kl 0.446 / 0.376; anchor_distill 0.575 / 0.603; plan_distill 0.626 / 0.668

- decoding own slot arm / base (primary, slot 2, activity, scene): 0.642 / 0.629, 0.492 / 0.489, 0.479 / 0.470, 0.585 / 0.579

## Verdict: **ADOPT** — (a) on all datasets: True; (b) and (c) together on 2 of 3 datasets
