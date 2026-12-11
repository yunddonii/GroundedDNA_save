# RO / TSOT table — CURB family, nus, e009 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CURBRO vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0257 [-0.2390, 0.1991] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.6775 | 0.6548 | 0.6448 | met |
| own_precision | slot4/scene | 0.8173 | 0.8100 | 0.8000 | met |
| own_E1 | slot1/object | 0.1055 | 0.1081 | 0.0973 | met |
| own_E1 | slot4/scene | 0.0506 | 0.0509 | 0.0458 | met |
| A_ap | object | 0.4346 | 0.4364 | 0.4264 | met |
| A_ap | scene | 0.6133 | 0.6111 | 0.6011 | met |
| legacy_map | - | 0.6934 | 0.6929 | 0.6849 | met |
| gf_tie_map | - | 0.5243 | 0.5230 | 0.5150 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9151 | 0.9158 | 0.9058 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CURBTSOT vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.1743 [-0.4153, 0.0419] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.7548 | 0.6548 | 0.6448 | met |
| own_precision | slot4/scene | 0.8239 | 0.8100 | 0.8000 | met |
| own_E1 | slot1/object | 0.1114 | 0.1081 | 0.0973 | met |
| own_E1 | slot4/scene | 0.0384 | 0.0509 | 0.0458 | NOT met |
| A_ap | object | 0.4265 | 0.4364 | 0.4264 | met |
| A_ap | scene | 0.6021 | 0.6111 | 0.6011 | met |
| legacy_map | - | 0.6758 | 0.6929 | 0.6849 | NOT met |
| gf_tie_map | - | 0.4972 | 0.5230 | 0.5150 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.8978 | 0.9158 | 0.9058 | NOT met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_E1/slot4/scene, legacy_map, gf_tie_map, p_shared_d0
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_E1/slot4/scene, legacy_map, gf_tie_map, p_shared_d0

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.2324 | 0.5484 | 0.5195 | 0.0816 | 0.4671 | 0.5211 | 0.5211 | 1.0000 |
| CURBRO | 0.2200 | 0.5477 | 0.2219 | 0.0816 | 0.5563 | 0.5902 | 0.5902 | 1.0000 |
| CURBTSOT | 0.2229 | 0.5758 | 0.4854 | 0.0796 | 0.4650 | 0.4658 | 0.4610 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
