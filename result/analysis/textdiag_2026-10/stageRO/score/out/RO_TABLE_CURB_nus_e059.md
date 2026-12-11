# RO / TSOT table — CURB family, nus, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CURBRO vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff 0.0171 [-0.0534, 0.1143] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.7303 | 0.7211 | 0.7111 | met |
| own_precision | slot4/scene | 0.8351 | 0.8260 | 0.8160 | met |
| own_E1 | slot1/object | 0.0968 | 0.0970 | 0.0873 | met |
| own_E1 | slot4/scene | 0.0406 | 0.0421 | 0.0379 | met |
| A_ap | object | 0.4301 | 0.4241 | 0.4141 | met |
| A_ap | scene | 0.5979 | 0.5994 | 0.5894 | met |
| legacy_map | - | 0.6776 | 0.6794 | 0.6714 | met |
| gf_tie_map | - | 0.4992 | 0.5020 | 0.4940 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9269 | 0.9355 | 0.9255 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CURBTSOT vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0210 [-0.0933, 0.0495] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.7229 | 0.7211 | 0.7111 | met |
| own_precision | slot4/scene | 0.8257 | 0.8260 | 0.8160 | met |
| own_E1 | slot1/object | 0.1006 | 0.0970 | 0.0873 | met |
| own_E1 | slot4/scene | 0.0422 | 0.0421 | 0.0379 | met |
| A_ap | object | 0.4104 | 0.4241 | 0.4141 | NOT met |
| A_ap | scene | 0.5954 | 0.5994 | 0.5894 | met |
| legacy_map | - | 0.6666 | 0.6794 | 0.6714 | NOT met |
| gf_tie_map | - | 0.4909 | 0.5020 | 0.4940 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9207 | 0.9355 | 0.9255 | NOT met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, A_ap/object, legacy_map, gf_tie_map, p_shared_d0
- dataset met (R1, descriptive sensitivity only): no; failed: primary, A_ap/object, legacy_map, gf_tie_map, p_shared_d0

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.1638 | 0.5922 | 0.4481 | 0.0676 | 0.4365 | 0.5191 | 0.5191 | 1.0000 |
| CURBRO | 0.1581 | 0.6092 | 0.1585 | 0.0676 | 0.5326 | 0.5802 | 0.5802 | 1.0000 |
| CURBTSOT | 0.1400 | 0.6196 | 0.4835 | 0.0852 | 0.4539 | 0.4622 | 0.4590 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
