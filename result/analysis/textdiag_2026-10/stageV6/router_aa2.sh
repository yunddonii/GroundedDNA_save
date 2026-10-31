#!/usr/bin/env bash
# Addendum AA2 router readings (2026-10-26; copy of router_ab.sh): stageRA/top1_diag.py, router_grounding.py --modes T,D and router_probe.py --modes T,D (COCO GT maps,
# 1,000 held-out rows) on the final checkpoints of V6c1fK64apG0PSAe15, V6c1fK64apG0PSAe10 and the base V6c1fK64apG0PS, N44, seeds 42-44 (9 runs x 3 tools),
# all from the frozen source snapshot ra_20261025 (built by the chain from the pinned tree). Free GPUs only, at most 6 queues; per-job timeouts
# inside the queue scripts; ends with an output count. Outputs stageRA/out/aa2_{t1,gr,rp}_<arm>_s<seed>.json.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 90
export GDNA_SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261025
[ -s $GDNA_SNAP/model_siglip2.py ] && grep -q "routing_space" $GDNA_SNAP/model_siglip2.py || { echo "snapshot $GDNA_SNAP missing or stale"; exit 1; }
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
awk '$1 == "coco" && $2 ~ /^V6c1fK64apG0PS(Ae15|Ae10)?_N44$/ && $3 ~ /^(42|43|44)$/ {print $2, $3, $4}' $B/eval_runs.txt | sort -u > aa2_runs.txt
[ "$(wc -l < aa2_runs.txt)" -eq 9 ] || { echo "expected 9 runs, got $(wc -l < aa2_runs.txt)"; exit 1; }
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 1 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "no free GPU for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
NQ=${#G[@]}; [ $NQ -gt 6 ] && NQ=6
rm -f jobs_aa2_t1_q* jobs_aa2_gr_q* jobs_aa2_rp_q*; i=0
while read -r arm seed rd; do
  q=$((i % NQ)); i=$((i + 1))
  echo "aa2_t1_${arm}_s${seed}|$rd|--targets coco_targets_v6c1f.npz" >> jobs_aa2_t1_q$q.txt
  echo "aa2_gr_${arm}_s${seed}|$rd|--targets coco_targets_v6c1f.npz --modes T,D" >> jobs_aa2_gr_q$q.txt
  echo "aa2_rp_${arm}_s${seed}|$rd|model_state_dict.pth|--targets coco_targets_v6c1f.npz --modes T,D" >> jobs_aa2_rp_q$q.txt
done < aa2_runs.txt
pids=(); for q in $(seq 0 $((NQ - 1))); do
  ( bash run_t1_queue.sh jobs_aa2_t1_q$q.txt ${G[$q]} && bash run_gr_queue.sh jobs_aa2_gr_q$q.txt ${G[$q]} && bash run_queue.sh jobs_aa2_rp_q$q.txt ${G[$q]} ) > aa2_router_q$q.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
n1=$(ls out/aa2_t1_*.json 2>/dev/null | wc -l); n2=$(ls out/aa2_gr_*.json 2>/dev/null | wc -l); n3=$(ls out/aa2_rp_*.json 2>/dev/null | wc -l)
echo "router readings: top1 $n1 of 9, grounding $n2 of 9, probe $n3 of 9 (GPUs ${G[*]:0:$NQ}); snapshot $GDNA_SNAP"
[ "$n1" -eq 9 ] && [ "$n2" -eq 9 ] && [ "$n3" -eq 9 ] || rc=1
exit $rc
