#!/usr/bin/env bash
# (2026-12-03, supervision groundeddna-ef step 4) one Flickr smoke cell: run_ro_smoke.sh GPU TAG ; same execution form as the T2CT cell runner
# (cd shared tree, env -u PYTHONPATH -u POSTBIO_DUMP, GDNA_NUM_SEMANTIC_PARTS=5, conda python), applied-source check before and after.
set -uo pipefail
G=$1; TAG=$2; WT=/home/yschoi/gdna_textdiag; D=$WT/result/analysis/textdiag_2026-10/stageRO
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; CMD=$(cat $D/cmdgen_20261203/cmds/$TAG.cmd) || exit 2
src() { ( cd $WT && sha256sum config.py model_siglip2.py train_siglip2.py ) | awk '{print $2"="$1}' | tr '\n' ' '; }
EXP="config.py=9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4 model_siglip2.py=ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f train_siglip2.py=b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c "
S0=$(src); [ "$S0" = "$EXP" ] || { echo "[ro-smoke] applied source mismatch at start: $S0"; exit 8; }
echo "GPU=$G TAG=$TAG"; echo "CMD=$CMD"; date '+%Y-%m-%d %H:%M:%S %Z'
cd $WT && timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$G" GDNA_NUM_SEMANTIC_PARTS=5 $PY ${CMD#python }; rc=$?
S1=$(src); [ "$S1" = "$EXP" ] || { echo "[ro-smoke] applied source changed during the run: $S1"; exit 9; }
date '+%Y-%m-%d %H:%M:%S %Z'; echo "[ro-smoke] $TAG rc=$rc source_start_end=OK"; exit $rc
