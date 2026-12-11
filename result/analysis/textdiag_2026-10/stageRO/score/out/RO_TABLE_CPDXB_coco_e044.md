# RO / TSOT table — CPDXB family, coco, e044 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CPDXBRO vs CPDXB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0070 [-0.0130, -0.0020] n 1000 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8124 | 0.7903 | 0.7803 | met |
| own_precision | slot3/A | 0.3162 | 0.2624 | 0.2524 | met |
| own_precision | slot4/L | 0.6151 | 0.5927 | 0.5827 | met |
| own_E1 | slot1/O | 0.0759 | 0.0815 | 0.0733 | met |
| own_E1 | slot3/A | 0.1794 | 0.1480 | 0.1332 | met |
| own_E1 | slot4/L | 0.3585 | 0.3458 | 0.3112 | met |
| A_ap | O | 0.4696 | 0.4621 | 0.4521 | met |
| A_ap | A | 0.2257 | 0.2123 | 0.2023 | met |
| A_ap | L | 0.4287 | 0.4392 | 0.4292 | NOT met |
| legacy_map | - | 0.6233 | 0.6171 | 0.6091 | met |
| gf_tie_map | - | 0.4696 | 0.4621 | 0.4541 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9584 | 0.9579 | 0.9479 | met |
| s10 interval | - | 0.4039 | 0.3971 | not all < 0 | met |

- dataset met (R2, binding): no; failed: A_ap/L
- dataset met (R1, descriptive sensitivity only): no; failed: A_ap/L

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff 0.0030 [-0.0090, 0.0150] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.7967 | 0.7903 | 0.7803 | met |
| own_precision | slot3/A | 0.2754 | 0.2624 | 0.2524 | met |
| own_precision | slot4/L | 0.5993 | 0.5927 | 0.5827 | met |
| own_E1 | slot1/O | 0.0912 | 0.0815 | 0.0733 | met |
| own_E1 | slot3/A | 0.1466 | 0.1480 | 0.1332 | met |
| own_E1 | slot4/L | 0.3474 | 0.3458 | 0.3112 | met |
| A_ap | O | 0.4652 | 0.4621 | 0.4521 | met |
| A_ap | A | 0.2069 | 0.2123 | 0.2023 | met |
| A_ap | L | 0.4217 | 0.4392 | 0.4292 | NOT met |
| legacy_map | - | 0.6187 | 0.6171 | 0.6091 | met |
| gf_tie_map | - | 0.4652 | 0.4621 | 0.4541 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9567 | 0.9579 | 0.9479 | met |
| s10 interval | - | 0.3932 | 0.3971 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary, A_ap/L
- dataset met (R1, descriptive sensitivity only): no; failed: primary, A_ap/L

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.3490 | 0.4221 | 0.6718 | 0.1395 | 0.4646 | 0.4500 | 0.4500 | 1.0000 |
| CPDXBRO | 0.3520 | 0.4254 | 0.3276 | 0.1395 | 0.5559 | 0.5537 | 0.5537 | 1.0000 |
| CPDXBTSOT | 0.3180 | 0.4539 | 0.4988 | 0.0867 | 0.4537 | 0.5355 | 0.5314 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
