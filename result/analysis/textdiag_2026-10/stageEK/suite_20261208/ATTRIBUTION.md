# EK suite attribution (2026-12-08)
- Run: run_suite.sh (pytest tests/ --continue-on-collection-errors), EK tree before the supervision-46 helper fix; source unchanged during the run.
  Result 121 failed / 2115 passed / 55 skipped / 1 error (11-29 baseline stageT2CT/suite_applied_20261129: 100 / 2115 / 55 / 1).
- The 21 new test_stage_ek tests pass; 0 tests gone from the failure list; the collection error is the same (EIO on /data).
- 21 tests that passed on 11-29 now fail (new_failed_vs_20261129.txt: test_cache_provenance_gate x3, test_phase3_selection_matrix x18).
  Two inspected tracebacks: OSError [Errno 5] Input/output error (dna_utils/run_identity.py:210 file digest; cache gate).
- Attribution run: the same 21 test ids on a scratch copy of the tree with the three PRE-change source files (design/pre_change,
  SHA256SUMS OK) and without tests/test_stage_ek.py: 21 failed in 6.60 s. They fail without the EK change: environment (the /data
  disk, EIO since 11-30), not EK.
