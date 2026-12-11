#!/usr/bin/env bash
# suite23 (stage V7 U2 RNG fix, 2026-11-13): full pytest after the CUDA-RNG fix in enable_rigid_local (config / model / loss / trainer + tests/test_u2_rigid_codebook.py),
# compared with stagePD/known_sorted.txt; pytest exit code checked; sources hashed before and after. Sandboxed RNG mutant ran before (2/2 new tests fail on the pre-fix line).
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stageV7/suite23; K=result/analysis/textdiag_2026-10/stagePD/known_sorted.txt; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $S
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py tests/test_u2_rigid_codebook.py models/semantic_router.py models/sparse_ot.py > $S/source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 timeout 2700 $PY -m pytest -q -p no:cacheprovider tests/ > $S/suite23.log 2>&1; rc=$?
grep '^FAILED' $S/suite23.log | sed 's/ - .*//' | sort > $S/failed.txt
tail -1 $S/suite23.log > $S/summary.txt
comm -23 $S/failed.txt $K > $S/new_failures.txt
sha256sum -c --quiet $S/source_before.txt > $S/source_after.txt 2>&1; src=$?
echo "suite rc=$rc $(cat $S/summary.txt) new_vs_known=$(wc -l < $S/new_failures.txt) source_unchanged_rc=$src"
grep -qE "[0-9]+ passed" $S/summary.txt; sumok=$?
[ $rc -le 1 ] && [ $sumok -eq 0 ] && [ $src -eq 0 ]; rc2=$?
echo "run_suite23 rc=$rc2 (finished; new failures listed in new_failures.txt for attribution)"; exit $rc2
