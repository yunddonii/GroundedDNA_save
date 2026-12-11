#!/usr/bin/env bash
# (2026-11-25, stage BB D-b) FULL text-prefix build (--full) for the three train-split caches. NOT cleared yet: submitted as a request
# after the 64-row sample passed (out/pc_20261125); run only after the supervision confirms it.
# Usage: run_full.sh <GPU index>        (one idle GPU; checked with nvidia-smi before launch)
# - verifies the pin file (sha256sum -c) before any work; refuses if any of the three new cache folders or the log folder exists;
# - builds flickr25k, nuswide, mscoco in that order into <source>_pfx10t (new folder, same filesystem; source files hard-linked,
#   arrays .partial until every check passes, then meta.json with text_positive_controls_pass true);
# - each dataset under its own timeout; stops at the FIRST failure (no retry, no next dataset) and exits with that status.
set -u
GPU=${1:?usage: run_full.sh GPU}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$HERE/PINS_BB_TEXTPFX_FULL_20261125.txt
LOG=$HERE/out/full_20261125
C=/home/yschoi/gdna_cache_dense
declare -A SRC=([flickr25k]=flickr25k_clip_tokens_s1_v6f_pfx10 [nuswide]=nuswide_clip_tokens_s1_v6f_pfx10 [mscoco]=mscoco_clip_tokens_s1_v6c1f_pfx10)
[ -f "$PINS" ] || { echo "pin file missing: $PINS"; exit 2; }
sha256sum -c --quiet "$PINS" || { echo "pin check FAILED"; exit 3; }
[ -e "$LOG" ] && { echo "refusing: $LOG exists"; exit 4; }
for ds in flickr25k nuswide mscoco; do [ -e "$C/${SRC[$ds]}t" ] && { echo "refusing: $C/${SRC[$ds]}t exists"; exit 4; }; done
mkdir -p "$LOG"
echo "start $(date '+%F %T')  GPU $GPU  logs $LOG"
for ds in flickr25k nuswide mscoco; do
  OUT=$C/${SRC[$ds]}t
  echo "=== $ds -> $OUT $(date '+%T')"
  env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 \
    timeout --kill-after=60 1800 "$PY" "$HERE/build_text_prefix.py" --dataset $ds --full --out_dir "$OUT" > "$LOG/full_$ds.log" 2>&1
  rc=$?
  echo "=== $ds rc=$rc $(date '+%T')"
  if [ $rc -ne 0 ]; then
    echo "STOP: $ds failed (rc $rc); later datasets not run; $OUT and $LOG/full_$ds.log kept as they are"; exit $rc
  fi
done
echo "all three built $(date '+%F %T')"
exit 0
