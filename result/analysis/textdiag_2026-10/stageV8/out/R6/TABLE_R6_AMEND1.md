# TABLE_R6 — Amendment 1 (2026-11-19; supervision R6 completion audit item 1; TABLE_R6.md 9dec97fe is kept unchanged)

In TABLE_R6 the column 'all' and 'datasets meeting all' did NOT include the axis guard. Split here: base_conditions_met = the 6.3 conditions vs CURRENT (and, for NULG, vs NUL); eligible_for_expansion = base_conditions_met AND no axis-guard hit. No model output was regenerated; values are read from TABLE_R6.json.

| arm | dataset | base_conditions_met | axis guard hit | eligible_for_expansion |
|---|---|---|---|---|
| NUL | coco_T10W15 | False | True | False |
| NUL | nus_base | False | True | False |
| NUL | flickr25k_base | False | True | False |
| NUL | totals | 0 / 3 | | 0 / 3 (needs >= 2) |
| NULG | coco_T10W15 | False | True | False |
| NULG | nus_base | False | True | False |
| NULG | flickr25k_base | False | True | False |
| NULG | totals | 0 / 3 | | 0 / 3 (needs >= 2) |

Both arms: 0 / 3 on the base conditions alone, so the outcome does not depend on the guard. The guard is not relaxed after results.
