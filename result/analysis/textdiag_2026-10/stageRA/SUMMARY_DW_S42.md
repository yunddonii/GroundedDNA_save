# Addendum DW — seed 42: caption-free local EMA writer (--ema_writer notext) vs its parent (global-first DNA, validation)

Parents: COCO T10W15 (N44), NUS base (N9), Flickr base (N9); same seed / split / scorers. Axes primary / slot 2 / action / scene.
INCOMPLETE = a value missing or non-finite (never 0-filled). Validity is computed on the DB rows. One seed: a cost screen, not a final judgement.

## coco (parent coco_T10W15)

| reading | parent s42 | DW s42 | Δ |
|---|---|---|---|
| val mAP@R | 0.6260 | 0.6375 | +0.0115 |
| validity / length (DB rows) | not recorded for the parent outputs | 1.0000 / 15 | |
| U/N | 0.464 | 0.388 | -0.076 |
| pair collision | 1.47e-03 | 2.86e-03 | +1.40e-03 |
| U_K / U_R / U_B | 0.510 / 0.470 / 0.464 | 0.438 / 0.394 / 0.388 | |
| S4 | 0.594 | 0.547 | -0.046 |
| own lift per axis | 6.16 / 5.04 / 3.71 / 5.19 | 6.68 / 4.54 / 5.41 / 5.93 | rel +8.5% / -9.9% / +45.8% / +14.3% |
| decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 | 0.563 / 0.646 / 0.566 / 0.591 | 0.008 / -0.012 / -0.014 / 0.007 |
| shuffled-codon control | 0.205 / 0.302 / 0.212 / 0.130 | 0.198 / 0.287 / 0.221 / 0.141 | |
| coverage (min) | 0.999 | 0.999 | |
| P(share | d = 0) | 0.249 / 0.118 / 0.059 / 0.384 | 0.270 / 0.106 / 0.086 / 0.439 | |
| P(share | d = 1) | 0.077 / 0.036 / 0.032 / 0.134 | 0.086 / 0.035 / 0.026 / 0.141 | |
| lift at d = 1 | 1.89 / 1.52 / 2.03 / 1.81 | 2.13 / 1.50 / 1.63 / 1.90 | |
| base P(share) | 0.040 / 0.023 / 0.016 / 0.074 | 0.040 / 0.023 / 0.016 / 0.074 | |

per-dataset: Δ mAP >= -.008 / Δ U >= -.05 / own >= -5 % on every axis -> ✗; ΔS4 >= 0 and real gain -> ✗
required report values: complete; DW validity / 15 nt: ok

## nus (parent nus_base)

| reading | parent s42 | DW s42 | Δ |
|---|---|---|---|
| val mAP@R | 0.6929 | 0.6827 | -0.0102 |
| validity / length (DB rows) | not recorded for the parent outputs | 1.0000 / 15 | |
| U/N | 0.548 | 0.519 | -0.029 |
| pair collision | 1.33e-03 | 1.20e-03 | -1.30e-04 |
| U_K / U_R / U_B | 0.621 / 0.566 / 0.548 | 0.594 / 0.533 / 0.519 | |
| S4 | 0.700 | 0.625 | -0.075 |
| own lift per axis | 6.44 / 3.31 / 7.98 / 5.07 | 5.97 / 3.15 / 6.94 / 4.45 | rel -7.3% / -4.8% / -13.0% / -12.2% |
| decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 | 0.442 / 0.739 / 0.624 / 0.508 | 0.017 / -0.009 / -0.019 / -0.005 |
| shuffled-codon control | 0.125 / 0.444 / 0.300 / 0.155 | 0.125 / 0.440 / 0.313 / 0.154 | |
| coverage (min) | 0.996 | 0.999 | |
| P(share | d = 0) | 0.162 / 0.472 / 0.194 / 0.317 | 0.150 / 0.450 / 0.169 / 0.278 | |
| P(share | d = 1) | 0.051 / 0.251 / 0.026 / 0.145 | 0.065 / 0.230 / 0.054 / 0.107 | |
| lift at d = 1 | 2.01 / 1.76 / 1.09 / 2.33 | 2.57 / 1.61 / 2.21 / 1.72 | |
| base P(share) | 0.025 / 0.143 / 0.024 / 0.062 | 0.025 / 0.143 / 0.024 / 0.062 | |

per-dataset: Δ mAP >= -.008 / Δ U >= -.05 / own >= -5 % on every axis -> ✗; ΔS4 >= 0 and real gain -> ✗
required report values: complete; DW validity / 15 nt: ok

## flickr25k (parent flickr25k_base)

| reading | parent s42 | DW s42 | Δ |
|---|---|---|---|
| val mAP@R | 0.7425 | 0.7555 | +0.0130 |
| validity / length (DB rows) | not recorded for the parent outputs | 1.0000 / 15 | |
| U/N | 0.536 | 0.531 | -0.006 |
| pair collision | 1.96e-03 | 1.97e-03 | +9.88e-06 |
| U_K / U_R / U_B | 0.633 / 0.558 / 0.536 | 0.637 / 0.550 / 0.531 | |
| S4 | 0.447 | 0.448 | +0.001 |
| own lift per axis | 5.94 / 2.26 / 4.54 / 3.51 | 5.52 / 2.44 / 4.62 / 3.69 | rel -7.1% / +8.1% / +1.8% / +5.0% |
| decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 | 0.410 / 0.698 / 0.532 / 0.523 | 0.002 / 0.018 / -0.003 / -0.019 |
| shuffled-codon control | 0.194 / 0.377 / 0.260 / 0.214 | 0.184 / 0.382 / 0.258 / 0.227 | |
| coverage (min) | 0.994 | 0.988 | |
| P(share | d = 0) | 0.170 / 0.201 / 0.075 / 0.147 | 0.158 / 0.217 / 0.076 / 0.154 | |
| P(share | d = 1) | 0.053 / 0.128 / 0.031 / 0.061 | 0.063 / 0.137 / 0.026 / 0.070 | |
| lift at d = 1 | 1.83 / 1.44 / 1.88 / 1.46 | 2.20 / 1.54 / 1.56 / 1.67 | |
| base P(share) | 0.029 / 0.089 / 0.016 / 0.042 | 0.029 / 0.089 / 0.016 / 0.042 | |

per-dataset: Δ mAP >= -.008 / Δ U >= -.05 / own >= -5 % on every axis -> ✗; ΔS4 >= 0 and real gain -> ✓
required report values: complete; DW validity / 15 nt: ok

Seed-42 core gate (pre-registered): all three datasets meet the base conditions: no; datasets with ΔS4 >= 0 and a real gain: 1 of 3 -> fail
Required report complete: yes; DW validity / 15 nt anomaly: no
Expansion: FAIL: the remaining 6 cells are not run (cost stop; not a general refutation)
