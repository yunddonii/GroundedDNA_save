# Addendum U — NUS: per-slot fixed-statistic centering (arm) vs per-image axis centering (v6 base)

Paired by seed; deployed codes, codon level; T = 0.15; n = 3, descriptive, no test. Rule fixed in addendum U.

## N9 (V6K64apG0PS_N9 vs V6K64apG0_N9)

| seed | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | P2 arm vs OFF |
|---|---|---|---|---|---|---|---|
| 42 | +0.740 / +0.644 | +1.240 / +0.730 / +0.241 / +0.747 | +0.856 / +0.754 / +0.249 / +0.717 | 0.706 / 0.699 | 0.555 / 0.537 | 0.695 / 0.620 | +1.149 |
| 43 | +0.614 / +0.650 | +0.374 / +0.621 / +0.690 / +0.772 | +0.723 / +0.627 / +0.680 / +0.571 | 0.706 / 0.710 | 0.560 / 0.548 | 0.696 / 0.607 | +0.512 |
| 44 | +0.552 / +0.592 | +0.618 / +0.818 / +0.191 / +0.581 | +0.514 / +0.644 / +0.733 / +0.475 | 0.697 / 0.692 | 0.543 / 0.567 | 0.691 / 0.625 | +0.589 |

- (a) P1 {42: True, 43: True, 44: True}, P2 Δ vs OFF [1.149, 0.512, 0.589] → holds

## N14 (V6K64apG0PS_N14 vs V6K64apG0_N14)

| seed | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | P2 arm vs OFF |
|---|---|---|---|---|---|---|---|
| 42 | +0.776 / +0.565 | +0.911 / +0.848 / +0.468 / +0.876 | +0.688 / +0.776 / +0.201 / +0.596 | 0.694 / 0.690 | 0.562 / 0.557 | 0.682 / 0.598 | +0.899 |
| 43 | +0.751 / +0.753 | +0.917 / +0.562 / +0.750 / +0.777 | +1.028 / +0.702 / +0.630 / +0.652 | 0.696 / 0.699 | 0.562 / 0.547 | 0.672 / 0.579 | +0.832 |
| 44 | +0.569 / +0.590 | +0.667 / +0.623 / +0.414 / +0.571 | +0.823 / +0.532 / +0.604 / +0.401 | 0.694 / 0.701 | 0.563 / 0.552 | 0.681 / 0.595 | +0.533 |

- (a) P1 {42: True, 43: True, 44: True}, P2 Δ vs OFF [0.899, 0.832, 0.533] → holds

## Rule (nus)

- (a) P1 + P2 at both lengths: True
- (b) mean Δ mAP@R +0.0004 (≥ −.008): True
- (c) mean Δ R ≥ −T/2 per axis: primary_object +0.016 ok; condition +0.028 ok; action -0.057 ok; scene_type +0.152 ok
- dataset passes: **True**

