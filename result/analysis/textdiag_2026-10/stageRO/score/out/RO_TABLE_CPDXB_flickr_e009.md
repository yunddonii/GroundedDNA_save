# RO / TSOT table — CPDXB family, flickr, e009 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. Flickr SR axes are PROVISIONAL: R2 (BINDING) treats them as not evaluable, so Flickr is not evaluable for the semantic verdict (not evidence of worsening); R1 evaluates them as descriptive sensitivity only.

## CPDXBRO vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.1293 [-0.3071, -0.0101] n 495 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8257 | 0.8280 | 0.8180 | met |
| own_precision | slot4/scene | 0.8462 | 0.8516 | 0.8416 | met |
| own_E1 | slot1/object | 0.0489 | 0.0482 | 0.0433 | met |
| own_E1 | slot4/scene | 0.0647 | 0.0656 | 0.0590 | met |
| A_ap | object | 0.6794 | 0.6776 | 0.6676 | met |
| A_ap | scene | 0.7165 | 0.7194 | 0.7094 | met |
| legacy_map | - | 0.7476 | 0.7482 | 0.7402 | met |
| gf_tie_map | - | 0.7552 | 0.7558 | 0.7478 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9662 | 0.9558 | 0.9458 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2)
- dataset met (R1, descriptive sensitivity only): yes; failed: -

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.2283 [-0.4182, -0.0828] n 495 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8868 | 0.8280 | 0.8180 | met |
| own_precision | slot4/scene | 0.8813 | 0.8516 | 0.8416 | met |
| own_E1 | slot1/object | 0.0701 | 0.0482 | 0.0433 | met |
| own_E1 | slot4/scene | 0.0788 | 0.0656 | 0.0590 | met |
| A_ap | object | 0.6803 | 0.6776 | 0.6676 | met |
| A_ap | scene | 0.7527 | 0.7194 | 0.7094 | met |
| legacy_map | - | 0.7607 | 0.7482 | 0.7402 | met |
| gf_tie_map | - | 0.7685 | 0.7558 | 0.7478 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9752 | 0.9558 | 0.9458 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2)
- dataset met (R1, descriptive sensitivity only): yes; failed: -

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.2700 | 0.5620 | 0.6694 | 0.0937 | 0.4356 | 0.4719 | 0.4719 | 1.0000 |
| CPDXBRO | 0.2600 | 0.5787 | 0.2640 | 0.0937 | 0.5409 | 0.5543 | 0.5543 | 1.0000 |
| CPDXBTSOT | 0.2380 | 0.5858 | 0.6157 | 0.0530 | 0.4076 | 0.4806 | 0.4710 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
