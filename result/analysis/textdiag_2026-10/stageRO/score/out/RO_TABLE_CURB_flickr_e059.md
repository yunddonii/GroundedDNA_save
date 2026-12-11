# RO / TSOT table — CURB family, flickr, e059 (seed 42; validation)

Own-base comparisons only (arm - own base). NA = undefined / unsupported = not met. Flickr SR axes are PROVISIONAL: R2 (BINDING) treats them as not evaluable, so Flickr is not evaluable for the semantic verdict (not evidence of worsening); R1 evaluates them as descriptive sensitivity only.

## CURBRO vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff -0.0242 [-0.0586, 0.0081] n 495 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8735 | 0.8793 | 0.8693 | met |
| own_precision | slot4/scene | 0.6557 | 0.6063 | 0.5963 | met |
| own_E1 | slot1/object | 0.0445 | 0.0467 | 0.0420 | met |
| own_E1 | slot4/scene | 0.0819 | 0.0949 | 0.0854 | NOT met |
| A_ap | object | 0.6369 | 0.6405 | 0.6305 | met |
| A_ap | scene | 0.6797 | 0.6732 | 0.6632 | met |
| legacy_map | - | 0.7030 | 0.7018 | 0.6938 | met |
| gf_tie_map | - | 0.7104 | 0.7091 | 0.7011 | met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9793 | 0.9670 | 0.9570 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2)
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_E1/slot4/scene

## CURBTSOT vs CURB

- primary (d = 0 AND both labelled AND no shared label; queries with >= 1 label): diff 0.0040 [-0.0323, 0.0404] n 495 -> NOT met

| guard | axis | arm | base | threshold | result |
|---|---|---|---|---|---|
| own_precision | slot1/object | 0.8732 | 0.8793 | 0.8693 | met |
| own_precision | slot4/scene | 0.6165 | 0.6063 | 0.5963 | met |
| own_E1 | slot1/object | 0.0428 | 0.0467 | 0.0420 | met |
| own_E1 | slot4/scene | 0.0846 | 0.0949 | 0.0854 | NOT met |
| A_ap | object | 0.6302 | 0.6405 | 0.6305 | NOT met |
| A_ap | scene | 0.6831 | 0.6732 | 0.6632 | met |
| legacy_map | - | 0.6884 | 0.7018 | 0.6938 | NOT met |
| gf_tie_map | - | 0.6954 | 0.7091 | 0.7011 | NOT met |
| label-overlap proxy P(>=1 shared label \| d=0) | - | 0.9677 | 0.9670 | 0.9570 | met |
| s10 interval | - | NA | NA | not all < 0 | n/a |

- dataset met (R2, binding): no; failed: primary, own_precision/slot1/object (provisional, not evaluable under R2), own_precision/slot4/scene (provisional, not evaluable under R2), own_E1/slot1/object (provisional, not evaluable under R2), own_E1/slot4/scene (provisional, not evaluable under R2), A_ap/object (provisional, not evaluable under R2), A_ap/scene (provisional, not evaluable under R2), legacy_map, gf_tie_map
- dataset met (R1, descriptive sensitivity only): no; failed: primary, own_E1/slot4/scene, A_ap/object, legacy_map, gf_tie_map

## Descriptive (no item)

| row | P(d10 = 0) | distinct gallery code rate | pc_dep | pc_T | ct | agree_pre | agree_post | post coverage |
|---|---|---|---|---|---|---|---|---|
| CURB | 0.0800 | 0.7000 | 0.6133 | 0.0960 | 0.4179 | 0.4411 | 0.4411 | 1.0000 |
| CURBRO | 0.0720 | 0.7180 | 0.2997 | 0.0960 | 0.4672 | 0.4900 | 0.4900 | 1.0000 |
| CURBTSOT | 0.0940 | 0.7071 | 0.5494 | 0.0839 | 0.4045 | 0.4197 | 0.4174 | 1.0000 |

agree_pre = vs routing_matrix_premask (pre-sparse entropic teacher plan); agree_post = vs the postmask target the loss uses (TSOT: sparse UOT plan). A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself.

Scope: passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. The label-overlap proxy keeps unlabelled gallery items in its denominator; it is not confirmed-negative precision.
