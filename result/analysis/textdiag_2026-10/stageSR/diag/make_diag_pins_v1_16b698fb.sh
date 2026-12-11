#!/usr/bin/env bash
# Write PINS_D1D2.txt once (tmp -> rename; refuses an existing file).
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag
A=/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations
P=$D/PINS_D1D2.txt
[ ! -e "$P" ] || { echo "exists: $P"; exit 4; }
sha256sum $D/diag_d1d2.py $D/run_d1d2.sh $D/tests/conftest.py $D/tests/test_d1d2.py $A/instances_train2014.json $A/instances_val2014.json \
  $D/../SCORE_PINS_attempt2_20261125.txt > "$P.tmp"
mv "$P.tmp" "$P"; wc -l "$P"; sha256sum -c --quiet "$P" && echo "verify ok"
