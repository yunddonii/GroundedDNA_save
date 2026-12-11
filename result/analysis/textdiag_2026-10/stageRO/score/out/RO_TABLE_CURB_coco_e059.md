# RO / TSOT table — CURB family, coco, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CURBRO vs CURB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0060 [-0.0120, 0.0000] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8557 | 0.7976 | 0.7876 | met |
| own_precision | slot3/A | 0.2970 | 0.2716 | 0.2616 | met |
| own_precision | slot4/L | 0.5921 | 0.5792 | 0.5692 | met |
| own_E1 | slot1/O | 0.0739 | 0.0668 | 0.0601 | met |
| own_E1 | slot3/A | 0.1943 | 0.1967 | 0.1770 | met |
| own_E1 | slot4/L | 0.3226 | 0.3125 | 0.2812 | met |
| A_ap | O | 0.4672 | 0.4635 | 0.4535 | met |
| A_ap | A | 0.2279 | 0.2187 | 0.2087 | met |
| A_ap | L | 0.4011 | 0.3986 | 0.3886 | met |
| legacy_map | - | 0.6212 | 0.6182 | 0.6102 | met |
| gf_tie_map | - | 0.4672 | 0.4635 | 0.4555 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9628 | 0.9547 | 0.9447 | met |
| s10 interval | - | 0.4029 | 0.3959 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CURBTSOT vs CURB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0030 [-0.0120, 0.0050] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8243 | 0.7976 | 0.7876 | met |
| own_precision | slot3/A | 0.2532 | 0.2716 | 0.2616 | NOT met |
| own_precision | slot4/L | 0.6320 | 0.5792 | 0.5692 | met |
| own_E1 | slot1/O | 0.0629 | 0.0668 | 0.0601 | met |
| own_E1 | slot3/A | 0.2199 | 0.1967 | 0.1770 | met |
| own_E1 | slot4/L | 0.4019 | 0.3125 | 0.2812 | met |
| A_ap | O | 0.4538 | 0.4635 | 0.4535 | met |
| A_ap | A | 0.2143 | 0.2187 | 0.2087 | met |
| A_ap | L | 0.4184 | 0.3986 | 0.3886 | met |
| legacy_map | - | 0.6115 | 0.6182 | 0.6102 | met |
| gf_tie_map | - | 0.4538 | 0.4635 | 0.4555 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9491 | 0.9547 | 0.9447 | met |
| s10 interval | - | 0.3975 | 0.3959 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary, own_precision/slot3/A, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot3/A, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.2640 | 0.4799 | 0.7683 | 0.1614 | 0.4769 | 0.4300 | 0.4300 | 1.0000 |
| CURBRO | 0.2480 | 0.4940 | 0.4398 | 0.1614 | 0.5420 | 0.5138 | 0.5138 | 1.0000 |
| CURBTSOT | 0.2630 | 0.4966 | 0.6913 | 0.1549 | 0.4754 | 0.4156 | 0.4125 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
