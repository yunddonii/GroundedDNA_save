# RO / TSOT table — CURB family, coco, e044 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CURBRO vs CURB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0050 [-0.0100, 0.0000] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8499 | 0.8007 | 0.7907 | met |
| own_precision | slot3/A | 0.3181 | 0.2767 | 0.2667 | met |
| own_precision | slot4/L | 0.5371 | 0.5090 | 0.4990 | met |
| own_E1 | slot1/O | 0.0733 | 0.0728 | 0.0656 | met |
| own_E1 | slot3/A | 0.1574 | 0.1784 | 0.1606 | NOT met |
| own_E1 | slot4/L | 0.3596 | 0.3458 | 0.3112 | met |
| A_ap | O | 0.4736 | 0.4692 | 0.4592 | met |
| A_ap | A | 0.2212 | 0.2137 | 0.2037 | met |
| A_ap | L | 0.4099 | 0.4096 | 0.3996 | met |
| legacy_map | - | 0.6283 | 0.6260 | 0.6180 | met |
| gf_tie_map | - | 0.4736 | 0.4692 | 0.4612 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9580 | 0.9541 | 0.9441 | met |
| s10 interval | - | 0.4022 | 0.3952 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary, own_E1/slot3/A
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_E1/slot3/A

## CURBTSOT vs CURB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff 0.0030 [-0.0060, 0.0120] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.7634 | 0.8007 | 0.7907 | NOT met |
| own_precision | slot3/A | 0.2374 | 0.2767 | 0.2667 | NOT met |
| own_precision | slot4/L | 0.5125 | 0.5090 | 0.4990 | met |
| own_E1 | slot1/O | 0.0781 | 0.0728 | 0.0656 | met |
| own_E1 | slot3/A | 0.1742 | 0.1784 | 0.1606 | met |
| own_E1 | slot4/L | 0.3705 | 0.3458 | 0.3112 | met |
| A_ap | O | 0.4373 | 0.4692 | 0.4592 | NOT met |
| A_ap | A | 0.2081 | 0.2137 | 0.2037 | met |
| A_ap | L | 0.4101 | 0.4096 | 0.3996 | met |
| legacy_map | - | 0.5970 | 0.6260 | 0.6180 | NOT met |
| gf_tie_map | - | 0.4373 | 0.4692 | 0.4612 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9517 | 0.9541 | 0.9441 | met |
| s10 interval | - | 0.3933 | 0.3952 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/O, own_precision/slot3/A, A_ap/O, legacy_map, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot1/O, own_precision/slot3/A, A_ap/O, legacy_map, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.2970 | 0.4637 | 0.7818 | 0.1616 | 0.4722 | 0.4291 | 0.4291 | 1.0000 |
| CURBRO | 0.2690 | 0.4831 | 0.4334 | 0.1616 | 0.5452 | 0.5147 | 0.5147 | 1.0000 |
| CURBTSOT | 0.2660 | 0.4979 | 0.6816 | 0.1489 | 0.4741 | 0.4155 | 0.4131 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
