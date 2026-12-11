#!/usr/bin/env bash
# EK full suite on the FINAL EK tree (2026-12-08, after the supervision-46 helper fix). Same pytest call shape as earlier suites; basetemp in the session scratch (not /home result).
set -u
cd /home/yschoi/gdna_textdiag
O=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageEK/suite_20261208_final
sha256sum config.py loss_siglip2.py train_siglip2.py tests/test_stage_ek.py > $O/source_before.txt
timeout --kill-after=60 3600 env CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 /home/yschoi/.conda/envs/dna_hashing/bin/python -B -m pytest -q -rfE -p no:cacheprovider --continue-on-collection-errors --basetemp=/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pt_suite_ek_final tests/ > $O/suite.log 2>&1
rc=$?
sha256sum config.py loss_siglip2.py train_siglip2.py tests/test_stage_ek.py > $O/source_after.txt
grep '^FAILED ' $O/suite.log | sed 's/ - .*//' | sort > $O/failed.txt; grep '^ERROR ' $O/suite.log | sed 's/ - .*//' | sort > $O/errors.txt
tail -1 $O/suite.log > $O/summary.txt
rm -rf /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pt_suite_ek_final
echo "pytest rc=$rc"
exit $rc
