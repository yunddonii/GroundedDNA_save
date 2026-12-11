# RO / TSOT table — CPDXB family, nus, e009 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CPDXBRO vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.1295 [-0.3420, 0.0181] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.7560 | 0.7407 | 0.7307 | met |
| own_precision | slot4/scene | 0.8548 | 0.8450 | 0.8350 | met |
| own_E1 | slot1/object | 0.1072 | 0.1036 | 0.0932 | met |
| own_E1 | slot4/scene | 0.0531 | 0.0529 | 0.0476 | met |
| A_ap | object | 0.4407 | 0.4420 | 0.4320 | met |
| A_ap | scene | 0.6210 | 0.6240 | 0.6140 | met |
| legacy_map | - | 0.6985 | 0.7012 | 0.6932 | met |
| gf_tie_map | - | 0.5246 | 0.5278 | 0.5198 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9101 | 0.9008 | 0.8908 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.1076 [-0.3706, 0.1257] n 1050 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.7255 | 0.7407 | 0.7307 | NOT met |
| own_precision | slot4/scene | 0.8570 | 0.8450 | 0.8350 | met |
| own_E1 | slot1/object | 0.1015 | 0.1036 | 0.0932 | met |
| own_E1 | slot4/scene | 0.0496 | 0.0529 | 0.0476 | met |
| A_ap | object | 0.4172 | 0.4420 | 0.4320 | NOT met |
| A_ap | scene | 0.6170 | 0.6240 | 0.6140 | met |
| legacy_map | - | 0.6912 | 0.7012 | 0.6932 | NOT met |
| gf_tie_map | - | 0.5169 | 0.5278 | 0.5198 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9061 | 0.9008 | 0.8908 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object, A_ap/object, legacy_map, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot1/object, A_ap/object, legacy_map, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.2724 | 0.5086 | 0.5311 | 0.0915 | 0.4730 | 0.5681 | 0.5681 | 1.0000 |
| CPDXBRO | 0.2781 | 0.5056 | 0.1703 | 0.0915 | 0.5824 | 0.6481 | 0.6481 | 1.0000 |
| CPDXBTSOT | 0.2771 | 0.5168 | 0.5092 | 0.0658 | 0.4678 | 0.5726 | 0.5658 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
