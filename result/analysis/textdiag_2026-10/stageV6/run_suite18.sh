#!/usr/bin/env bash
# suite18 (rerun of suite17 after the same-image fix of SN; suite17 was stopped mid-run and its rc=0 was a runner defect: it ignored pytest's own exit code). Addenda SN / TC: --cibhash_slot_negatives, --cibhash_dynamic_tau_space centered, model output text_part_centered):
# full pytest on the worktree against the known-failure list; the sandboxed mutant battery ran before (8/8 killed). Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py tests/test_cibhash_slot_negatives_centered_tau.py > $S/suite18_source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite18.log 2>&1; rc=$?
grep '^FAILED' $S/suite18.log | sed 's/ - .*//' | sort > $S/suite18_failed.txt
tail -1 $S/suite18.log > $S/suite18_summary.txt
comm -23 $S/suite18_failed.txt $S/known_sorted.txt > $S/suite18_new_failures.txt
sha256sum -c --quiet $S/suite18_source_before.txt > $S/suite18_source_after.txt 2>&1; src=$?
echo "suite rc=$rc $(cat $S/suite18_summary.txt) new_failures=$(wc -l < $S/suite18_new_failures.txt) source_unchanged_rc=$src"
# pytest rc 0 (all pass) or 1 (test failures) only; anything else = the run did not finish (killed, timeout, collection error)
grep -qE "[0-9]+ passed" $S/suite18_summary.txt; sumok=$?
[ $rc -le 1 ] && [ $sumok -eq 0 ] && [ ! -s $S/suite18_new_failures.txt ] && [ $src -eq 0 ]; rc2=$?
echo "run_suite18 rc=$rc2"; exit $rc2
