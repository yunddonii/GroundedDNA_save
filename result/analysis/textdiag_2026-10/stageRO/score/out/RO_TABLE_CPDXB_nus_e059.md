# RO / TSOT table — CPDXB family, nus, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CPDXBRO vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.1857 [-0.3086, -0.0867] n 1050 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.6709 | 0.6372 | 0.6272 | met |
| own_precision | slot4/scene | 0.8216 | 0.8077 | 0.7977 | met |
| own_E1 | slot1/object | 0.1019 | 0.1027 | 0.0924 | met |
| own_E1 | slot4/scene | 0.0406 | 0.0431 | 0.0388 | met |
| A_ap | object | 0.4209 | 0.4227 | 0.4127 | met |
| A_ap | scene | 0.6135 | 0.6096 | 0.5996 | met |
| legacy_map | - | 0.6809 | 0.6779 | 0.6699 | met |
| gf_tie_map | - | 0.5042 | 0.5006 | 0.4926 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9367 | 0.9283 | 0.9183 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): yes; failed: -
- dataset met (R1, descriptive sensitivity only): yes; failed: -

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0876 [-0.2457, 0.0505] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.6063 | 0.6372 | 0.6272 | NOT met |
| own_precision | slot4/scene | 0.8342 | 0.8077 | 0.7977 | met |
| own_E1 | slot1/object | 0.0844 | 0.1027 | 0.0924 | NOT met |
| own_E1 | slot4/scene | 0.0438 | 0.0431 | 0.0388 | met |
| A_ap | object | 0.3997 | 0.4227 | 0.4127 | NOT met |
| A_ap | scene | 0.6028 | 0.6096 | 0.5996 | met |
| legacy_map | - | 0.6778 | 0.6779 | 0.6699 | met |
| gf_tie_map | - | 0.5027 | 0.5006 | 0.4926 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9137 | 0.9283 | 0.9183 | NOT met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object, own_E1/slot1/object, A_ap/object, p_shared_d0
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot1/object, own_E1/slot1/object, A_ap/object, p_shared_d0

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.2219 | 0.5455 | 0.4261 | 0.0600 | 0.4381 | 0.5696 | 0.5696 | 1.0000 |
| CPDXBRO | 0.1962 | 0.5525 | 0.1034 | 0.0600 | 0.5557 | 0.6276 | 0.6276 | 1.0000 |
| CPDXBTSOT | 0.1800 | 0.5798 | 0.4171 | 0.0494 | 0.4395 | 0.5712 | 0.5675 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
