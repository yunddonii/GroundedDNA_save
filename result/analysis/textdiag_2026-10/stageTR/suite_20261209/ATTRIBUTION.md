# TR full suite (2026-12-09 18:56:08-19:07:24 KST, tmux tr_suite_20261209, rc 1, 676 s)
Tree: the final TR tree (config 0b4e952e, router 94cfcf23, model 98c51040, train 39b20830, tests/test_stage_tr.py 8356a621);
source_before.txt = source_after.txt (no edit during the run). CPU only (CUDA_VISIBLE_DEVICES empty), GDNA_NUM_SEMANTIC_PARTS=5.

Result: 121 failed (119 FAILED + 2 SUBFAILED), 2198 passed, 55 skipped, 1 error.
Reference: stageTK/suite_20261209 (TK pre-fix tree): 121 failed (119 + 2), 2162 passed, 55 skipped, 1 error.
- failed.txt: identical to the TK list (diff empty). errors.txt: identical (diff empty). SUBFAILED lines: identical (2).
- passed +36 = tests/test_stage_tr.py (35) + the A1 boundary-row test added to tests/test_stage_tk.py after the TK suite (1).
- No failure or error in tests/test_stage_tr.py or tests/test_stage_tk.py.
Reading: "no new failure from TR", not "suite PASS". The 121 inherited failures are the ids attributed earlier (stageTK
suite_20261209/ATTRIBUTION.md -> EK suite ATTRIBUTION: the 21 new since 11-29 = /data EIO).
Hashes: failed.txt 682aa3b7, errors.txt 993bcead, summary.txt d5bb0fd3.
