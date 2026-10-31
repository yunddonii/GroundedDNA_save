#!/usr/bin/env bash
# suite16 (args.txt minus-sign repair: dna_utils/args_txt_sign.py, scripts/regen_viz_routing.py, scripts/slot_role_probe.py, build_cmd.py): full pytest on the worktree,
# then the sandboxed mutant battery. Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; V=result/analysis/textdiag_2026-10/stageV6; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py dna_utils/args_txt_sign.py scripts/regen_viz_routing.py result/analysis/textdiag_2026-10/build_cmd.py scripts/slot_role_probe.py tests/test_args_txt_sign.py tests/test_routing_space.py tests/test_plan_distill_select.py > $S/suite16_source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite16.log 2>&1; rc=$?
grep '^FAILED' $S/suite16.log | sed 's/ - .*//' | sort > $S/suite16_failed.txt
tail -1 $S/suite16.log > $S/suite16_summary.txt
comm -23 $S/suite16_failed.txt $S/known_sorted.txt > $S/suite16_new_failures.txt
sha256sum -c --quiet $S/suite16_source_before.txt > $S/suite16_source_after.txt 2>&1; src=$?
echo "suite rc=$rc new_failures=$(wc -l < $S/suite16_new_failures.txt) source_unchanged_rc=$src"
timeout 1200 $PY $V/mutants_sign.py > $S/mutants16.log 2>&1; mrc=$?
tail -1 $S/mutants16.log
[ ! -s $S/suite16_new_failures.txt ] && [ $src -eq 0 ] && grep -q "8/8 killed; restored copy passes: True; worktree untouched: True" $S/mutants16.log; rc2=$?
echo "run_suite16 rc=$rc2"; exit $rc2
