# TK full suite (2026-12-09 02:43:30-02:54:54 KST, tmux tk_suite_20261209, rc 1 = pytest failures present)
- Tree = the TK tree BEFORE the supervision-20 denominator fix: config.py 5c2e34ee, models/semantic_router.py ad4eb5a0,
  model_siglip2.py d8621003, train_siglip2.py ad6b13b1, loss_siglip2.py (EK final, unchanged), tests/test_stage_tk.py 5cdcd96f
  (source_before.txt = source_after.txt). Copies of the two pre-fix files: ../design/pre_fix_20261209/.
- Result: 121 failed / 2162 passed / 55 skipped / 1 error. failed.txt and errors.txt are identical to the EK final-tree suite
  (../../stageEK/suite_20261208_final/, diff empty); no test_stage_tk test fails; +45 passed = tests/test_stage_tk.py. The failures
  are the ids attributed earlier (EK suite ATTRIBUTION: the 21 new since 11-29 = /data EIO). "No new failure from TK", not "suite PASS".
- Not rerun on the final tree (router 7ce93b5c, test 88001c7b): the fix changes only the denominator inside
  entropy_adaptive_topk_mask (reached only with the new flag on). Final-tree evidence: focused + related tests 175 passed
  (test_stage_tk 46, test_routing_sparse_ot, test_free_router, test_train_routing_mode, test_stage_ek) and the source mutant battery
  v2 (control 46 passed, 16/16 detected; ../validation/tk_source_mutants_v2_final_tree.out).
