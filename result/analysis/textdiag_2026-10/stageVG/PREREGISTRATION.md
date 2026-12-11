# stageVG — validation gaps on the frozen CURRENT recipe

Fixed 2026-11-05 before any new result, under decision_validation_gaps_20261105 (fcb28fba...). Existing validation checkpoints only; no training, GPU, official test, refit, R2 or APPROVAL_FILE. No new gate; results are reported as they are and do not change the recipe.

Exactly 24 CPU scorer calls, one pass, no retry, at most 12 at once with 4 threads each, GPU hidden, 60-minute bound (a call is not started past the bound or at /home <= 4100 MiB):
- V1 (9): collision_decomp on CURRENT, 3 datasets x seeds 42 / 43 / 44. Reads validity and length on the opt_train DB only. Stored U/N and pair are the parity control; a difference is reported.
- V2 (6): BIOG offline_mideval on NUS S2cK64G0OFF N9 and Flickr S2condK64G0OFF N9. Paired ON - OFF, mean, sample SD. Not mixed with RAW.
- V3 (9): BIOG hash-0 decoder on those 6 and COCO S2cK64G0OFFW15 N44. ON - OFF on 12 axes against the same seed's CURRENT hash-0 output.

inputs.json fixes the 18 checkpoints (digest, args digest, recipe, training seed, validation split seed 42) and the row files on all 9 ON / OFF pairs. jobs.txt is the exact list. Any missing or mismatched identity is INCOMPLETE, never substituted. OFF is a system control, not a single-factor text effect. V1 does not cover validation queries, the official test or refit codes.
