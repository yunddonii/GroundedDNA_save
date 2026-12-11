# RO / TSOT table — CPDXB family, coco, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. 

## CPDXBRO vs CPDXB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0140 [-0.0250, -0.0040] n 1000 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8187 | 0.7778 | 0.7678 | met |
| own_precision | slot3/A | 0.3148 | 0.2729 | 0.2629 | met |
| own_precision | slot4/L | 0.5919 | 0.5733 | 0.5633 | met |
| own_E1 | slot1/O | 0.0735 | 0.0790 | 0.0711 | met |
| own_E1 | slot3/A | 0.1905 | 0.1604 | 0.1444 | met |
| own_E1 | slot4/L | 0.3621 | 0.3471 | 0.3123 | met |
| A_ap | O | 0.4652 | 0.4582 | 0.4482 | met |
| A_ap | A | 0.2222 | 0.2118 | 0.2018 | met |
| A_ap | L | 0.4331 | 0.4302 | 0.4202 | met |
| legacy_map | - | 0.6188 | 0.6125 | 0.6045 | met |
| gf_tie_map | - | 0.4652 | 0.4582 | 0.4502 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9518 | 0.9539 | 0.9439 | met |
| s10 interval | - | 0.3987 | 0.3943 | not all < 0 | met |

- dataset met (R2, binding): yes; failed: -
- dataset met (R1, descriptive sensitivity only): yes; failed: -

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND caption similarity < the query's median over the gallery; all queries): diff -0.0130 [-0.0260, 0.0000] n 1000 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/O | 0.8068 | 0.7778 | 0.7678 | met |
| own_precision | slot3/A | 0.2463 | 0.2729 | 0.2629 | NOT met |
| own_precision | slot4/L | 0.5977 | 0.5733 | 0.5633 | met |
| own_E1 | slot1/O | 0.0853 | 0.0790 | 0.0711 | met |
| own_E1 | slot3/A | 0.1056 | 0.1604 | 0.1444 | NOT met |
| own_E1 | slot4/L | 0.3000 | 0.3471 | 0.3123 | NOT met |
| A_ap | O | 0.4657 | 0.4582 | 0.4482 | met |
| A_ap | A | 0.2016 | 0.2118 | 0.2018 | NOT met |
| A_ap | L | 0.4375 | 0.4302 | 0.4202 | met |
| legacy_map | - | 0.6210 | 0.6125 | 0.6045 | met |
| gf_tie_map | - | 0.4657 | 0.4582 | 0.4502 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9580 | 0.9539 | 0.9439 | met |
| s10 interval | - | 0.3988 | 0.3943 | not all < 0 | met |

- dataset met (R2, binding): no; failed: primary, own_precision/slot3/A, own_E1/slot3/A, own_E1/slot4/L, A_ap/A
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot3/A, own_E1/slot3/A, own_E1/slot4/L, A_ap/A

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.3440 | 0.4167 | 0.6777 | 0.1419 | 0.4681 | 0.4533 | 0.4533 | 1.0000 |
| CPDXBRO | 0.3320 | 0.4240 | 0.3263 | 0.1419 | 0.5589 | 0.5588 | 0.5588 | 1.0000 |
| CPDXBTSOT | 0.3050 | 0.4724 | 0.4992 | 0.0898 | 0.4523 | 0.5390 | 0.5347 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
