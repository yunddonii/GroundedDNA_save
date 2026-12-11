# EK final-tree suite (2026-12-08 18:07:57-18:19:17 KST, tmux ek_suite_20261208_final, rc 1 = pytest failures present)
- Tree = the frozen EK tree after the supervision-46 helper fix (config.py fac714c9, loss_siglip2.py 5cb0c16c, train_siglip2.py 994cd020,
  tests/test_stage_ek.py 984bc460; source_before.txt = source_after.txt).
- Result: 121 failed / 2117 passed / 55 skipped / 1 error (pre-fix EK run suite_20261208/: 121 / 2115 / 55 / 1).
- failed.txt and errors.txt are identical to the pre-fix run (diff empty); no test_stage_ek test fails; +2 passed = the two tests added
  for supervision 46 item 3. The 21 failures new since the 11-29 baseline are the same ids attributed to /data EIO in
  ../suite_20261208/ATTRIBUTION.md (they also fail on a pre-change copy). "No new failure from EK", not "suite PASS".
