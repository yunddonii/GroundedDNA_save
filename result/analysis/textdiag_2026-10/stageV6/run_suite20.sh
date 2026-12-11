#!/usr/bin/env bash
# suite20 (addendum SOT: --routing_sparse_ot_gamma_per_eps, models/sparse_ot.py, tests/test_routing_sparse_ot.py; mutants_sot.json 14/14 in a sandbox before): full pytest vs the known-failure list, pytest exit code checked.
# full pytest on the worktree against the known-failure list; the sandboxed mutant battery ran before (8/8 killed). Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py tests/test_cibhash_slot_negatives_centered_tau.py tests/test_routing_plan_detach_pool.py models/semantic_router.py models/sparse_ot.py tests/test_routing_sparse_ot.py > $S/suite20_source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite20.log 2>&1; rc=$?
grep '^FAILED' $S/suite20.log | sed 's/ - .*//' | sort > $S/suite20_failed.txt
tail -1 $S/suite20.log > $S/suite20_summary.txt
comm -23 $S/suite20_failed.txt $S/known_sorted.txt > $S/suite20_new_failures.txt
sha256sum -c --quiet $S/suite20_source_before.txt > $S/suite20_source_after.txt 2>&1; src=$?
echo "suite rc=$rc $(cat $S/suite20_summary.txt) new_failures=$(wc -l < $S/suite20_new_failures.txt) source_unchanged_rc=$src"
# pytest rc 0 (all pass) or 1 (test failures) only; anything else = the run did not finish (killed, timeout, collection error)
grep -qE "[0-9]+ passed" $S/suite20_summary.txt; sumok=$?
[ $rc -le 1 ] && [ $sumok -eq 0 ] && [ ! -s $S/suite20_new_failures.txt ] && [ $src -eq 0 ]; rc2=$?
echo "run_suite20 rc=$rc2"; exit $rc2
