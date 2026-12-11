#!/usr/bin/env bash
# suite30_db (stage BB D-b, 2026-11-25): full pytest on the shared tree after applying the D-b text-suffix source (pkg2), same options as
# run_suite29b.sh (--continue-on-collection-errors). Failed / collection-error sets compared with suite29b; pytest rc checked; sources
# hashed before and after; pytest temp in the scratchpad (removed afterwards).
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stageBB/suite30_db; B29=result/analysis/textdiag_2026-10/stageBB/suite29b
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; T=/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pt_suite30_db
[ -e "$S" ] && { echo "refusing: $S exists"; exit 4; }
mkdir -p $S
sha256sum model_siglip2.py loss_siglip2.py train_siglip2.py config.py dataloaders.py dna_utils/clip_suffix_identity.py tests/test_clip_vision_suffix.py tests/test_clip_text_suffix.py models/semantic_router.py models/sparse_ot.py > $S/source_before.txt
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 PYTHONDONTWRITEBYTECODE=1 timeout 2700 $PY -m pytest -q -p no:cacheprovider --basetemp=$T --continue-on-collection-errors tests/ > $S/suite30_db.log 2>&1; rc=$?
rm -rf "$T"
grep '^FAILED' $S/suite30_db.log | sed 's/ - .*//' | sort > $S/failed.txt
grep '^ERROR' $S/suite30_db.log | sed 's/ - .*//' | sort > $S/errors.txt
grep '^ERROR' $B29/suite29b.log | sed 's/ - .*//' | sort > $S/errors_suite29b.txt
tail -1 $S/suite30_db.log > $S/summary.txt
comm -23 $S/failed.txt <(sort $B29/failed.txt) > $S/new_failed_vs_suite29b.txt
comm -13 $S/failed.txt <(sort $B29/failed.txt) > $S/gone_failed_vs_suite29b.txt
comm -23 $S/errors.txt $S/errors_suite29b.txt > $S/new_errors_vs_suite29b.txt
comm -13 $S/errors.txt $S/errors_suite29b.txt > $S/gone_errors_vs_suite29b.txt
sha256sum -c --quiet $S/source_before.txt > $S/source_after.txt 2>&1; src=$?
echo "suite rc=$rc $(cat $S/summary.txt) new_failed=$(wc -l < $S/new_failed_vs_suite29b.txt) gone_failed=$(wc -l < $S/gone_failed_vs_suite29b.txt) new_errors=$(wc -l < $S/new_errors_vs_suite29b.txt) gone_errors=$(wc -l < $S/gone_errors_vs_suite29b.txt) source_unchanged_rc=$src"
grep -qE "[0-9]+ passed" $S/summary.txt; sumok=$?
[ $rc -le 1 ] && [ $sumok -eq 0 ] && [ $src -eq 0 ]; rc2=$?
echo "run_suite30_db rc=$rc2 (finished; differences listed for attribution)"; exit $rc2
