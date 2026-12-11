#!/usr/bin/env bash
# Start the two COCO post chains once run_vc_chain.sh has launched the cells (the posts check the v6 COCO reference caches up front,
# and the chain builds those caches first). Bounded wait.
set -u
V=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; t0=$(date +%s)
until [ -s $V/n_queues_vc.txt ]; do [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 30; done
$T vc_post2_c1 bash $V/post_v6coco.sh c1 | head -1; $T vc_post2_c2 bash $V/post_v6coco.sh c2 | head -1
echo "posts started $(date '+%F %T')"
