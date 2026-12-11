# RO / TSOT table — CURB family, flickr, e009 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. Flickr SR axes are PROVISIONAL: R2 (BINDING) treats them as not evaluable, so Flickr is not evaluable for the semantic verdict (not evidence of worsening); R1 evaluates them as descriptive sensitivity only.

## CURBRO vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0202 [-0.0828, 0.0627] n 495 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8894 | 0.8873 | 0.8773 | met |
| own_precision | slot4/scene | 0.8384 | 0.8374 | 0.8274 | met |
| own_E1 | slot1/object | 0.0628 | 0.0606 | 0.0546 | met |
| own_E1 | slot4/scene | 0.0627 | 0.0591 | 0.0532 | met |
| A_ap | object | 0.6711 | 0.6723 | 0.6623 | met |
| A_ap | scene | 0.7203 | 0.7129 | 0.7029 | met |
| legacy_map | - | 0.7434 | 0.7425 | 0.7345 | met |
| gf_tie_map | - | 0.7510 | 0.7501 | 0.7421 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9628 | 0.9700 | 0.9600 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2)
- dataset met (R1, descriptive sensitivity only): no; failed: primary

## CURBTSOT vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0768 [-0.1495, -0.0101] n 495 -> met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8496 | 0.8873 | 0.8773 | NOT met |
| own_precision | slot4/scene | 0.8000 | 0.8374 | 0.8274 | NOT met |
| own_E1 | slot1/object | 0.0573 | 0.0606 | 0.0546 | met |
| own_E1 | slot4/scene | 0.0566 | 0.0591 | 0.0532 | met |
| A_ap | object | 0.6594 | 0.6723 | 0.6623 | NOT met |
| A_ap | scene | 0.7103 | 0.7129 | 0.7029 | met |
| legacy_map | - | 0.7253 | 0.7425 | 0.7345 | NOT met |
| gf_tie_map | - | 0.7325 | 0.7501 | 0.7421 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9693 | 0.9700 | 0.9600 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2), legacy_map, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: own_precision/slot1/object, own_precision/slot4/scene, A_ap/object, legacy_map, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.3140 | 0.5364 | 0.8615 | 0.0978 | 0.3982 | 0.4155 | 0.4155 | 1.0000 |
| CURBRO | 0.2700 | 0.5747 | 0.3183 | 0.0978 | 0.4968 | 0.5039 | 0.5039 | 1.0000 |
| CURBTSOT | 0.2420 | 0.6029 | 0.6270 | 0.0670 | 0.3966 | 0.4084 | 0.4050 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
