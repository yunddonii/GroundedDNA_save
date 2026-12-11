#!/usr/bin/env bash
# (2026-11-25, stage BB D-b) 64-row positive-control run of the text-prefix builder (report only; no cache written).
# NOT cleared yet: submitted as an execution plan (DB_TEXT_CONSUMERS v3 section 12.3); run only after the supervision confirms it.
# Usage: run_pc.sh <GPU index>        (one idle GPU; checked with nvidia-smi before launch)
# - verifies the pin file (sha256sum -c) before any work; refuses an existing output folder;
# - runs flickr25k, nuswide, mscoco in that order, each under its own timeout; stops at the FIRST failure (no retry, no next dataset);
# - exits with the failing child's status (or 0 when all three pass).
set -u
GPU=${1:?usage: run_pc.sh GPU}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$HERE/PINS_BB_TEXTPFX_PC_20261125.txt
OUT=$HERE/out/pc_20261125
[ -f "$PINS" ] || { echo "pin file missing: $PINS"; exit 2; }
sha256sum -c --quiet "$PINS" || { echo "pin check FAILED"; exit 3; }
[ -e "$OUT" ] && { echo "refusing: $OUT exists"; exit 4; }
mkdir -p "$OUT"
echo "start $(date '+%F %T')  GPU $GPU  out $OUT"
for ds in flickr25k nuswide mscoco; do
  echo "=== $ds $(date '+%T')"
  env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 \
    timeout --kill-after=60 1800 "$PY" "$HERE/build_text_prefix.py" --dataset $ds --pc_rows 64 --report_dir "$OUT" > "$OUT/pc_text_$ds.log" 2>&1
  rc=$?
  echo "=== $ds rc=$rc $(date '+%T')"
  if [ $rc -ne 0 ]; then
    echo "STOP: $ds failed (rc $rc); later datasets not run; report / log kept in $OUT"; exit $rc
  fi
done
echo "all three passed $(date '+%F %T')"
exit 0
