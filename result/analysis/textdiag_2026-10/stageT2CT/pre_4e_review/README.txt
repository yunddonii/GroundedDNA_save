(2026-11-29 18:49 KST) Files as reviewed by supervision groundeddna-4e (CURB-ENTRY-ERROR-REPORT), preserved before the fix:
  check_t2ct_gnest_01ea3238.py  run_t2ct_curb_df02df0b.sh  test_t2ct_curb_6eea6617.py  run_curb_mutants_6df567f5.py  make_t2ct_curb_pins_*.sh
Finding (accepted): entry_gate had no per-entry / per-stage exception handling, so one entry's missing args.txt, duplicate key, broken
runtime sidecar JSON or malformed cells.txt line raised out of the 9-entry loop: later entries were not evaluated and gnest_gate.json was
not written (exit nonzero, so no false pass, but the per-entry evidence contract was broken).
Mutation battery run 1 (tmux t2ct_curb_mutants_run1_20261129, started 18:47:40) was STOPPED BY ME at 18:49 during its baseline, because
the checker and tests it copied were about to change; its rc=1 / "baseline must pass" line is the effect of that kill (pytest killed),
not a test result. Its log is battery_run1_stopped_by_me_20261129.log. No mutant was run. A new battery runs on the fixed files.
