#!/usr/bin/env bash
# Addendum H launcher: wait until the F cells on this GPU slot finish (pdf_q<q>.status has rc=), then run the offline A/AP students (stride 3).
set -u; q=$1; RUNS=/data/yschoi/gdna_p3exec_authority/runs; S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; t0=$(date +%s)
until grep -q '^rc=' "$RUNS/pdf_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for pdf_q$q"; exit 1; }; sleep 60; done
gpu=$(grep -h "^GPU=" $B/td1_coco_S2cPD2s35_N44_s42.log $B/td1_coco_S2cPD2s35_N44_s43.log $B/td1_coco_S2cPD2s35_N44_s44.log $B/td1_coco_S2cPD2s40_N44_s42.log $B/td1_coco_S2cPD2s40_N44_s43.log $B/td1_coco_S2cPD2s40_N44_s44.log 2>/dev/null | sed -n "$((q + 1))p" | cut -d= -f2); gpu=${gpu:-$q}
echo "slot q$q -> GPU $gpu"
exec bash $S/run_offline_queue_h.sh "$gpu" "$B" 3600 "$S/offline_jobs_h.txt" 3 "$q"
