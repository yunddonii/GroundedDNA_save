#!/usr/bin/env bash
# TR full suite on the TR tree (2026-12-09). Same pytest call shape as the EK suites; basetemp in the session scratch, removed after.
set -u
cd /home/yschoi/gdna_textdiag
O=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTR/suite_20261209
BT=/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pt_suite_tr
F="config.py models/semantic_router.py model_siglip2.py train_siglip2.py loss_siglip2.py tests/test_stage_tk.py tests/test_stage_tr.py"
sha256sum $F > $O/source_before.txt
timeout --kill-after=60 3600 env CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 /home/yschoi/.conda/envs/dna_hashing/bin/python -B -m pytest -q -rfE -p no:cacheprovider --continue-on-collection-errors --basetemp=$BT tests/ > $O/suite.log 2>&1
rc=$?
sha256sum $F > $O/source_after.txt
grep '^FAILED ' $O/suite.log | sed 's/ - .*//' | sort > $O/failed.txt; grep '^ERROR ' $O/suite.log | sed 's/ - .*//' | sort > $O/errors.txt
tail -1 $O/suite.log > $O/summary.txt
rm -rf $BT
echo "pytest rc=$rc"
exit $rc
