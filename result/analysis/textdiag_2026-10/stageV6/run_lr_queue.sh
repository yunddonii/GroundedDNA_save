#!/usr/bin/env bash
# usage: run_lr_queue.sh <gpu> <timeout_s> <cmd file> [<cmd file> ...] -- addendum LR1 queue: one cell at a time through stageL/run_queue_main.sh,
# then delete that finished cell's best-checkpoint copy (standing approval: best copies of finished runs) and record it. Exits non-zero if any
# cell failed.
set -u
gpu=$1; to=$2; shift 2
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; LOG=${PRUNE_LOG:-$B/pruned_best_checkpoints_20261026_lr1.txt}   # (addendum LR2) PRUNE_LOG names the record file
rc=0
for c in "$@"; do
  bash $Q $gpu $B $to $c || rc=1
  t=$(basename $c .cmd)
  for f in /home/yschoi/GroundedDNA/result/*_${t}+bs*/model_state_dict_best.pth; do
    [ -f "$f" ] || continue
    echo "$f $(sha256sum "$f" | cut -c1-16)" >> $LOG; rm -f "$f"
  done
done
exit "$rc"
