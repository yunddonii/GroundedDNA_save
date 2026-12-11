# VG — validation gaps on the frozen CURRENT recipe

Existing validation checkpoints only (CURRENT 9, OFF 9). No training, no GPU, no official test, no refit. No new gate, and nothing here changes the recipe. OFF is a system control: no text supervision, no caption-taught student, its own cache and settings, so ON - OFF is not a single-factor text effect.

Exit statuses: 24 of 24 zero.

## V1 CURRENT validity on the opt_train DB

Measured on the opt_train DB codes only. This does not validate validation queries, the official test or refit codes.

| dataset | seed | N | validity | length | U/N tuple / RAW / BIOG | pair | parity with stored U/N and pair |
|---|---|---|---|---|---|---|---|
| coco_T10W15 | 42 | 9000 | 1.0 | 15 | 0.5104 / 0.4703 / 0.4637 | 1.466e-03 | exact |
| coco_T10W15 | 43 | 9000 | 1.0 | 15 | 0.5019 / 0.4731 / 0.4620 | 1.502e-03 | exact |
| coco_T10W15 | 44 | 9000 | 1.0 | 15 | 0.5034 / 0.4590 / 0.4509 | 1.760e-03 | exact |
| nus_base | 42 | 9450 | 1.0 | 15 | 0.6213 / 0.5658 / 0.5484 | 1.335e-03 | exact |
| nus_base | 43 | 9450 | 1.0 | 15 | 0.6108 / 0.5613 / 0.5461 | 9.832e-04 | exact |
| nus_base | 44 | 9450 | 1.0 | 15 | 0.6031 / 0.5584 / 0.5444 | 1.059e-03 | exact |
| flickr25k_base | 42 | 4500 | 1.0 | 15 | 0.6333 / 0.5576 / 0.5364 | 1.959e-03 | exact |
| flickr25k_base | 43 | 4500 | 1.0 | 15 | 0.6653 / 0.5913 / 0.5816 | 1.712e-03 | exact |
| flickr25k_base | 44 | 4500 | 1.0 | 15 | 0.6427 / 0.5738 / 0.5616 | 1.915e-03 | exact |

V1: 9 of 9 complete; validity 1.0 and length 15 on 9 of 9; parity exact on 9 of 9.

## V2 NUS and Flickr BIOG OFF mAP@R

Validation queries -> opt_train DB, final BIOG, same-seed pairs. Not mixed with RAW values.

| dataset | seed | CURRENT | OFF | ON - OFF |
|---|---|---|---|---|
| nus_base | 42 | 0.6929 | 0.6490 | +0.0438 |
| nus_base | 43 | 0.6937 | 0.6524 | +0.0413 |
| nus_base | 44 | 0.6924 | 0.6442 | +0.0482 |
| nus_base | mean ± SD (ddof 1) | 0.6930 | 0.6485 ± 0.0041 | +0.0444 ± 0.0035 (3 of 3 positive) |
| flickr25k_base | 42 | 0.7425 | 0.6994 | +0.0431 |
| flickr25k_base | 43 | 0.7399 | 0.7051 | +0.0347 |
| flickr25k_base | 44 | 0.7323 | 0.6934 | +0.0389 |
| flickr25k_base | mean ± SD (ddof 1) | 0.7382 | 0.6993 ± 0.0059 | +0.0389 ± 0.0042 (3 of 3 positive) |

## V3 codon AP at hash 0, CURRENT and OFF

Dictionary from opt_train captions, AP on held-out rows, PYTHONHASHSEED 0 on both arms, same seed. Per axis: primary / slot 2 / action / scene.

| dataset | seed | CURRENT | OFF | ON - OFF | OFF hash 0 - stored OFF |
|---|---|---|---|---|---|
| coco_T10W15 | 42 | 0.556 / 0.658 / 0.580 / 0.584 | 0.454 / 0.595 / 0.479 / 0.458 | +0.1014 / +0.0630 / +0.1003 / +0.1262 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| coco_T10W15 | 43 | 0.571 / 0.669 / 0.568 / 0.618 | 0.455 / 0.581 / 0.484 / 0.474 | +0.1156 / +0.0876 / +0.0843 / +0.1441 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| coco_T10W15 | 44 | 0.559 / 0.666 / 0.577 / 0.602 | 0.448 / 0.559 / 0.468 / 0.466 | +0.1111 / +0.1066 / +0.1087 / +0.1359 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| coco_T10W15 | mean | 0.562 / 0.664 / 0.575 / 0.601 | 0.453 / 0.578 / 0.477 / 0.466 | +0.1094 / +0.0858 / +0.0978 / +0.1354 (SD 0.0072 / 0.0219 / 0.0124 / 0.0089; seeds positive 3 / 3 / 3 / 3) | |
| nus_base | 42 | 0.425 / 0.748 / 0.643 / 0.513 | 0.394 / 0.648 / 0.589 / 0.457 | +0.0311 / +0.0998 / +0.0541 / +0.0568 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| nus_base | 43 | 0.436 / 0.746 / 0.619 / 0.522 | 0.392 / 0.635 / 0.590 / 0.462 | +0.0438 / +0.1101 / +0.0288 / +0.0596 | +0.0000 / -0.0000 / +0.0000 / +0.0000 |
| nus_base | 44 | 0.419 / 0.744 / 0.636 / 0.520 | 0.386 / 0.632 / 0.577 / 0.463 | +0.0332 / +0.1122 / +0.0598 / +0.0563 | +0.0000 / -0.0000 / +0.0000 / +0.0000 |
| nus_base | mean | 0.427 / 0.746 / 0.633 / 0.518 | 0.391 / 0.638 / 0.585 / 0.461 | +0.0360 / +0.1074 / +0.0476 / +0.0576 (SD 0.0068 / 0.0066 / 0.0165 / 0.0018; seeds positive 3 / 3 / 3 / 3) | |
| flickr25k_base | 42 | 0.408 / 0.680 / 0.535 / 0.543 | 0.379 / 0.623 / 0.517 / 0.507 | +0.0300 / +0.0574 / +0.0178 / +0.0362 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| flickr25k_base | 43 | 0.421 / 0.676 / 0.524 / 0.512 | 0.381 / 0.630 / 0.519 / 0.492 | +0.0404 / +0.0460 / +0.0051 / +0.0200 | +0.0000 / +0.0000 / +0.0000 / +0.0000 |
| flickr25k_base | 44 | 0.411 / 0.702 / 0.521 / 0.518 | 0.364 / 0.618 / 0.501 / 0.485 | +0.0467 / +0.0831 / +0.0200 / +0.0330 | -0.0014 / +0.0000 / +0.0000 / +0.0000 |
| flickr25k_base | mean | 0.413 / 0.686 / 0.526 / 0.524 | 0.374 / 0.624 / 0.512 / 0.494 | +0.0390 / +0.0622 / +0.0143 / +0.0297 (SD 0.0085 / 0.0190 / 0.0080 / 0.0086; seeds positive 3 / 3 / 3 / 3) | |

V3: 9 of 9 complete. ON > OFF at hash 0: 12 of 12 axes on the 3-seed means; 36 of 36 seed-axis pairs. Smallest mean margin: +0.0143.

Row, split and caption identity: the 18 inputs carry validation split seed 42 and ratio .1 with their own training seed; ON and OFF caches share image_ids, opt_train_rows, source_rows, train_all_rows and visual_global on all 9 pairs (inputs.json). The has_text file differs between ON and OFF caches on NUS and Flickr; it is not an input to the split, and n_val, n_db, n_train and n_heldout are compared above. Decoder caption, row, axis and vocabulary fields are compared on all 9 pairs.

## What this closes

- V1 closed for CURRENT opt_train DB codes only. Validation queries, official test and refit codes are not covered.
- V2 closed for validation BIOG retrieval on NUS and Flickr. A system-control difference; official ON - OFF is not covered.
- V3 closed for ON - OFF at one hash on validation. Refit codes are not covered; AP stays tie-order dependent even with a fixed hash.

Not closed by this: R1, R2, refit semantic evidence, validation-DB baseline collisions, terminal no-shared-label collisions, composition, the match between past CURRENT training and the current source.
