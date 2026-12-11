#!/usr/bin/env bash
# suite29b (stage BB, 2026-11-25; rerun of suite29 with --continue-on-collection-errors because suite29 stopped at collection: tests/test_matrix_self_source_transition.py globs /data, EIO): full pytest after applying the BB clip_vision_suffix source (config / dataloaders /
# train_siglip2 / model_siglip2 + dna_utils/clip_suffix_identity.py + tests/test_clip_vision_suffix.py) to the worktree.
# Copy of stageV8/run_suite28.sh: compared with stagePD/known_sorted.txt and suite28's failed set; pytest rc checked;
# sources hashed before and after.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stageBB/suite29b; K=result/analysis/textdiag_2026-10/stagePD/known_sorted.txt
P28=result/analysis/textdiag_2026-10/stageV8/suite28/failed.txt; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $S
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py dataloaders.py dna_utils/clip_suffix_identity.py tests/test_clip_vision_suffix.py models/semantic_router.py models/sparse_ot.py > $S/source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider --continue-on-collection-errors tests/ > $S/suite29b.log 2>&1; rc=$?
grep '^FAILED' $S/suite29b.log | sed 's/ - .*//' | sort > $S/failed.txt
tail -1 $S/suite29b.log > $S/summary.txt
comm -23 $S/failed.txt $K > $S/new_failures.txt
comm -23 $S/failed.txt <(sort $P28) > $S/new_vs_suite28.txt
sha256sum -c --quiet $S/source_before.txt > $S/source_after.txt 2>&1; src=$?
echo "suite rc=$rc $(cat $S/summary.txt) new_vs_known=$(wc -l < $S/new_failures.txt) new_vs_suite28=$(wc -l < $S/new_vs_suite28.txt) source_unchanged_rc=$src"
grep -qE "[0-9]+ passed" $S/summary.txt; sumok=$?
[ $rc -le 1 ] && [ $sumok -eq 0 ] && [ $src -eq 0 ]; rc2=$?
echo "run_suite29b rc=$rc2 (finished; new failures listed for attribution)"; exit $rc2
