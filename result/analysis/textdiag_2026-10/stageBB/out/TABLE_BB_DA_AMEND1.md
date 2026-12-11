# Stage BB D-a — amendment 1 to TABLE_BB_DA (2026-11-25)

This amendment follows supervision audit `audit_BB_Da_results_Db_readonly_20261125.txt` §2.
- No computation was rerun. The original `TABLE_BB_DA.{md,json}`, `table_bb_run_20261125.log`, the training and scorer outputs, and the pins are unchanged.
- Every value below is read from `TABLE_BB_DA.json`.
- The verdict does not change: VB2 is not a seed-extension candidate (items met on 0 / 3 datasets; 2 needed).

## R1. Per-axis pattern (FZ → VB2); no causal reading

Per axis, three values move:
- E1: same-element codon sharing.
- U1: slot-codon sharing between pairs with no shared element.
- precision: P(shared element | same codon).

| dataset | axis | E1 | U1 | precision | pattern |
|---|---|---|---|---|---|
| COCO | primary | .2165 → .2105 (−) | .03102 → .02470 (−) | .2271 → .2641 (+) | E1 and U1 both down, precision up |
| COCO | slot 2 | .1790 → .1101 (−) | .03468 → .02498 (−) | .1099 → .0953 (−) | E1 and precision both down |
| COCO | action | .1991 → .2153 (+) | .04562 → .03665 (−) | .0657 → .0866 (+) | all three in the favourable direction |
| COCO | scene | .1726 → .1669 (−) | .02048 → .01643 (−) | .4026 → .4482 (+) | E1 and U1 both down, precision up |
| NUS | primary | .1836 → .2470 (+) | .02446 → .02521 (+) | .1625 → .2021 (+) | E1 and U1 both up, precision up |
| NUS | slot 2 | .1406 → .1378 (−) | .02904 → .04088 (+) | .4462 → .3593 (−) | E1 down, U1 up, precision down |
| NUS | action | .2937 → .4757 (+) | .03563 → .05790 (+) | .17062 → .17018 (−) | E1 and U1 both up, precision ≈ level |
| NUS | scene | .1817 → .1869 (+) | .02354 → .02467 (+) | .3394 → .3351 (−) | E1 and U1 both up, precision down |
| Flickr | primary | .1570 → .1117 (−) | .02472 → .02506 (+) | .1536 → .1130 (−) | E1 down, U1 up, precision down |
| Flickr | slot 2 | .1480 → .1215 (−) | .04840 → .04242 (−) | .2298 → .2184 (−) | E1 and U1 both down, precision down |
| Flickr | action | .1604 → .2075 (+) | .04294 → .04363 (+) | .0543 → .0682 (+) | E1 and U1 both up, precision up |
| Flickr | scene | .0943 → .1158 (+) | .02459 → .02921 (+) | .1447 → .1488 (+) | E1 and U1 both up, precision up |

Corrected reading:
- **Retracted.** In the 09:40:38 report I wrote that "COCO's precision gain comes from less sharing overall, not from more same-element sharing". That holds for primary and scene only. COCO action has E1 up, U1 down and precision up, all in the favourable direction. COCO slot 2 has E1 and precision both down.
- **NUS.** E1 rises on 3 / 4 axes, because slot 2 is the exception (.1406 → .1378). U1 rises on 4 / 4 axes.
- **Scope.** These are single-seed observations. No mechanism is claimed.

## R2. FZ − historical CPD

The earlier sentence implied a clean split between the input path and the training trajectory. It is replaced by the following.
- **What the equivalence check covered.** Same weights, old cached path vs new prefix path. It used one checkpoint: the Flickr 2-epoch FZ smoke, on its 500 validation rows. It was not a same-weight path comparison of the final checkpoints on the three datasets.
- **What FZ − CPD is.** A difference between separately trained runs. Possible contributors are prefix recomputation, numerics and the training trajectory. This result does not separate how much each one contributes.
- **Roles of the two controls.** FZ is the direct control for VB2. The historical CPD is a reference control only.
- No extra forward pass is needed for this correction, and none was run.

## R3. Population of each metric

| metric | population (COCO / NUS / Flickr) |
|---|---|
| near, E1, U1, precision, S4 (gstrat) | validation rows 1,000 / 1,050 / 500; Flickr without the extra DB rows (`rows_extra` 0) |
| decoding AP | fitted on opt_train 9,000 / 9,450 / 4,500 → read on held-out validation 1,000 / 1,050 / 500 |
| mAP@R | validation queries 1,000 / 1,050 / 500 → opt_train gallery 9,000 / 9,450 / 4,500 |
| whole-code collision, P(collision \| no shared label), U/N | opt_train DB 9,000 / 9,450 / 4,500 |
| usage | first 1,000 opt_train rows (separate diagnostic, not in the comparison) |

- **Replaces "validation rows only".** The table header's "validation rows only" was inaccurate and is replaced by the table above.
- **The two statements to keep apart.** No official or sealed test split was used. That does not mean every number comes from validation rows: some come from opt_train.
- **Flickr near.** It excludes the extra DB rows and is not compared directly with CPD.

## R4. mAP@R changes (VB2 − FZ)

| COCO | NUS | Flickr |
|---|---|---|
| +.00293428 | −.00413385 | +.00040004 |

- The 09:40:38 phrase "within ±.004" was wrong, because NUS is −.0041. The correct values are +.0029 / −.0041 / +.0004.
- The verdict does not change.

## R5. Scope of `full_cells_cleared=false`

- **What the flag means.** It applies to future runs: D-b, more seeds, and SR scoring of the BB arms are not cleared.
- **What it does not mean.** The six D-a cells were cleared on 2026-11-25 08:33 and completed. Their history is not withdrawn or turned into "uncleared" by this flag.
- **Two separate records.** Completion status and future execution rights are recorded apart.
- `scientific_goal_met=false` stays.
