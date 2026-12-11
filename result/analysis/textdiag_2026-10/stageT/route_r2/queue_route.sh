#!/usr/bin/env bash
# Terminal storage-route queue (prepared 2026-11-05; NOT ACTIVE until review). stageL/run_queue_main.sh with the route entry prefixed and no move to /home: the finished run dir stays
# on /data. No best-copy pruning and no deletion. Same timeout / env form, <stage>/<tag>.log, <stage>/cells.txt, <stage>/eval_runs.txt.
# Usage: queue_route.sh <route> <gpu> <stage_dir> <timeout_s> <cmdfile>...
set -u
ROUTE=$1; GPU=$2; STAGE=$3; TMO=$4; shift 4
WT=/home/yschoi/gdna_textdiag; PYB=/home/yschoi/.conda/envs/dna_hashing/bin; E=$WT/result/analysis/textdiag_2026-10/stageT/route_r2/entry_route.py
mkdir -p "$STAGE" "$ROUTE/result"; cd "$WT" || exit 90
rc_all=0
for f in "$@"; do
  tag=$(basename "$f" .cmd)
  if ls -d "$ROUTE"/result/*"_${tag}+"* >/dev/null 2>&1; then echo "$tag skip (exists)"; continue; fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
  echo "=== $tag start $(date '+%F %T') gpu=$GPU used=${used}MiB timeout=${TMO}s"
  CMD=$(cat "$f"); case "$CMD" in "python train_siglip2.py "*) ;; *) echo "unexpected command prefix: $tag"; exit 91;; esac
  ARGS=${CMD#python }
  ( echo "GPU=$GPU"; echo "CMD=python $E --route $ROUTE -- $ARGS"; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$TMO" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$GPU" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python "$E" --route "$ROUTE" -- ${ARGS}
    rc=$?; echo "rc=$rc"; date; exit "$rc" ) > "$STAGE/$tag.log" 2>&1
  rc=$?
  ( flock 9; echo "$rc|$tag|$CMD" >> "$STAGE/cells.txt" ) 9>"$STAGE/.lock"
  echo "=== $tag rc=$rc $(date '+%F %T')"
  if [ "$rc" -eq 0 ]; then
    dst=$(ls -d "$ROUTE"/result/*"_${tag}+"* 2>/dev/null | head -1)
    if [ -n "$dst" ] && [ -f "$dst/model_state_dict.pth" ]; then
      arm=$(echo "$tag" | sed -E 's/^td1_[a-z]+_//; s/_s[0-9]+$//'); seed=$(echo "$tag" | sed -E 's/.*_s([0-9]+)$/\1/')
      ( flock 9; echo "coco $arm $seed $dst" >> "$STAGE/eval_runs.txt" ) 9>"$STAGE/.lock"
    else
      echo "    WARN: no run dir with a final checkpoint (dst='$dst')"; rc_all=1
    fi
  else
    rc_all=1
  fi
done
exit "$rc_all"
