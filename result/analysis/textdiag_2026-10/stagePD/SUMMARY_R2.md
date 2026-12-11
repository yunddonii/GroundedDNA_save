# Addendum R2 — text adapter form: per-slot projection (CAS), shared projection (CA), MLP base

Paired by seed; deployed codes, codon level; n = 3, no test. Rule fixed in addendum R2.

## nus (T = 0.15; base S2condK64apG0_N9)

| arm | (a) P1/P2 | Δ mAP@R (b) | Δ S_obj | Δ R slot-2 (c) | Δ R scene (d) | R primary / slot-2 / activity / scene | mAP@R | unique | slot cos |
|---|---|---|---|---|---|---|---|---|---|
| CAS | ok | +0.0063 ok | -0.040 | +0.071 ok | -0.163 worse | +0.679 / +0.502 / +0.438 / +0.352 | 0.7122 | 0.530 | 0.612 |
| CA | ok | -0.0007 ok | -0.134 | +0.088 worse | -0.191 worse | +0.585 / +0.518 / +0.312 / +0.325 | 0.7053 | 0.535 | 0.628 |
| MLP base | — | — | — | — | — | +0.719 / +0.431 / +0.196 / +0.515 | 0.7060 | | |

- CAS − CA per seed: mAP [0.013, 0.01, -0.002]; Sobj [0.245, -0.162, 0.199]; R_C_scene_type [0.113, -0.11, 0.08]; R_C_condition [-0.008, 0.023, -0.064]

## flickr25k (T = 0.1; base S2condK64apG0_N9)

| arm | (a) P1/P2 | Δ mAP@R (b) | Δ S_obj | Δ R slot-2 (c) | Δ R scene (d) | R primary / slot-2 / activity / scene | mAP@R | unique | slot cos |
|---|---|---|---|---|---|---|---|---|---|
| CAS | ok | +0.0148 ok | +0.048 | -0.016 ok | -0.056 worse | +0.575 / +0.251 / +0.085 / +0.180 | 0.7549 | 0.584 | 0.772 |
| CA | ok | +0.0108 ok | +0.221 | -0.003 ok | -0.039 ok | +0.748 / +0.264 / +0.058 / +0.197 | 0.7509 | 0.608 | 0.759 |
| MLP base | — | — | — | — | — | +0.526 / +0.266 / -0.065 / +0.236 | 0.7402 | | |

- CAS − CA per seed: mAP [0.015, -0.004, 0.001]; Sobj [-0.289, -0.186, -0.044]; R_C_scene_type [0.12, -0.199, 0.027]; R_C_condition [0.0, -0.063, 0.023]

## coco (T = 0.18; base S2listK64apG0_N44)

| arm | (a) P1/P2 | Δ mAP@R (b) | Δ S_obj | Δ R slot-2 (c) | Δ R scene (d) | R primary / slot-2 / activity / scene | mAP@R | unique | slot cos |
|---|---|---|---|---|---|---|---|---|---|
| CAS | ok | +0.0081 ok | +0.040 | -0.025 ok | +0.049 ok | +0.566 / +0.057 / -0.005 / +0.367 | 0.6231 | 0.413 | 0.712 |
| CA | ok | +0.0057 ok | +0.106 | +0.083 ok | -0.146 worse | +0.591 / +0.164 / +0.089 / +0.171 | 0.6206 | 0.411 | 0.715 |
| MLP base | — | — | — | — | — | +0.462 / +0.081 / -0.031 / +0.317 | 0.6149 | | |

- CAS − CA per seed: mAP [0.008, 0.011, -0.011]; Sobj [0.001, 0.023, -0.223]; R_C_scene_type [0.158, 0.256, 0.173]; R_C_other_things [0.05, -0.044, -0.329]

## Choice for the rebuild: **MLP adapters** — CAS: (a) all True, (b)(c)(d) on 1 / 3; CA: (a) all True, (b)(c)(d) on 1 / 3
