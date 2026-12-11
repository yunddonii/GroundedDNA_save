# TK amendment 1: denominator fix before freezing (supervision groundeddna-20, 2026-12-09), written before any TK command is run
(PREREGISTRATION_TK.md is kept unchanged; where they differ, this amendment holds. Nothing in the arm, endpoints, rules or execution
plan changes.)

## A1. Finding and fix
- Finding (supervision, TK_router_source_review_20261209.json): the mask divided the retained mass by `clamp_min(1e-12)`. For a live
  row just above the floor (r = 1.1e-12, q = (.7, .1, .1, .1): k = 3, retained .99e-12) the output summed to .99 x target_row_sum,
  against the row-mass contract. No evidence that such rows occur in BU0ETK; not a failure of any run.
- Fix (models/semantic_router.py ad4eb5a0 -> 7ce93b5c): a live row is divided by its actual retained mass (always > 0: the row's
  largest entry, >= r/M, is always kept); non-live rows get the denominator 1 (torch.where evaluates both branches, so no 0/0).
- Test (tests/test_stage_tk.py 5cdcd96f -> 88001c7b): the boundary row keeps exactly its target mass (float64, rel 1e-12), a zero row
  stays zero, the backward is finite. Source mutant battery v2 adds M16 = the pre-fix clamped denominator: detected (1 failed);
  control 46 passed; 16/16 detected.

## A2. Final source hashes (replace section 2.1's)
config.py 5c2e34ee, models/semantic_router.py 7ce93b5c, model_siglip2.py d8621003, train_siglip2.py ad6b13b1, tests/test_stage_tk.py
88001c7b. Pre-fix copies: design/pre_fix_20261209/ (SHA256SUMS.txt).

## A3. Suite
The full suite ran once, on the pre-fix tree (suite_20261209/ATTRIBUTION.md): failed / error lists identical to the EK final suite,
+45 passed. It was not rerun after A1 (see that file for the final-tree evidence).

## A4. Out of scope (supervision item 3)
`--routing_hard` (argmax / Gumbel after the masks) would override the mask; it is off in all 11 commands and fixed by the shared-args
check. Its combination with the new mask is neither supported nor refused in this stage; it must be specified before any future use.
