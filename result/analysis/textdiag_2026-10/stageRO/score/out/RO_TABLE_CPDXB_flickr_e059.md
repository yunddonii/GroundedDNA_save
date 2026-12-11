# RO / TSOT table — CPDXB family, flickr, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. Flickr SR axes are PROVISIONAL: R2 (BINDING) treats them as not evaluable, so Flickr is not evaluable for the semantic verdict (not evidence of worsening); R1 evaluates them as descriptive sensitivity only.

## CPDXBRO vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff 0.0182 [-0.0121, 0.0566] n 495 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8777 | 0.8721 | 0.8621 | met |
| own_precision | slot4/scene | 0.8530 | 0.8465 | 0.8365 | met |
| own_E1 | slot1/object | 0.0490 | 0.0512 | 0.0461 | met |
| own_E1 | slot4/scene | 0.0607 | 0.0613 | 0.0551 | met |
| A_ap | object | 0.6556 | 0.6579 | 0.6479 | met |
| A_ap | scene | 0.7208 | 0.7134 | 0.7034 | met |
| legacy_map | - | 0.7278 | 0.7271 | 0.7191 | met |
| gf_tie_map | - | 0.7353 | 0.7346 | 0.7266 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9697 | 0.9774 | 0.9674 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2)
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CPDXBTSOT vs CPDXB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0141 [-0.0506, 0.0222] n 495 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8984 | 0.8721 | 0.8621 | met |
| own_precision | slot4/scene | 0.7098 | 0.8465 | 0.8365 | NOT met |
| own_E1 | slot1/object | 0.0550 | 0.0512 | 0.0461 | met |
| own_E1 | slot4/scene | 0.0994 | 0.0613 | 0.0551 | met |
| A_ap | object | 0.6335 | 0.6579 | 0.6479 | NOT met |
| A_ap | scene | 0.6987 | 0.7134 | 0.7034 | NOT met |
| legacy_map | - | 0.7076 | 0.7271 | 0.7191 | NOT met |
| gf_tie_map | - | 0.7147 | 0.7346 | 0.7266 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9770 | 0.9774 | 0.9674 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2), legacy_map, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_precision/slot4/scene, A_ap/object, A_ap/scene, legacy_map, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CPDXB | 0.1500 | 0.6498 | 0.5302 | 0.0776 | 0.4118 | 0.5032 | 0.5032 | 1.0000 |
| CPDXBRO | 0.1380 | 0.6722 | 0.1849 | 0.0776 | 0.4879 | 0.5623 | 0.5623 | 1.0000 |
| CPDXBTSOT | 0.1200 | 0.6569 | 0.4390 | 0.0586 | 0.4138 | 0.5177 | 0.5117 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
