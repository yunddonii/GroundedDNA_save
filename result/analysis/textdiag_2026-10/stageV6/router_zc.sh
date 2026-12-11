#!/usr/bin/env bash
# Addendum Z-C router readings (2026-10-23): stageRA/router_probe.py --modes T,D and stageRA/router_grounding.py --modes T,D (COCO GT maps) on the
# final checkpoints of V6c1fK64apG0PSS and V6c1fK64apG0PS, N44 and N39, seeds 42-44 (12 runs x 2 tools). Free GPUs only (no compute app), at most 6
# queues; per-job timeout 1800 s inside the queue scripts; bounded waits; ends with an output count. Outputs stageRA/out/zc_{rp,gr}_<arm>_s<seed>.json.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 90
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
awk '$1 == "coco" && $2 ~ /^V6c1fK64apG0PSS?_N(44|39)$/ && $3 ~ /^(42|43|44)$/ {print $2, $3, $4}' $B/eval_runs.txt | sort -u > zc_runs.txt
[ "$(wc -l < zc_runs.txt)" -eq 12 ] || { echo "expected 12 runs, got $(wc -l < zc_runs.txt)"; exit 1; }
t0=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 1 ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "no free GPU for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
NQ=${#G[@]}; [ $NQ -gt 6 ] && NQ=6
rm -f jobs_zc_rp_q* jobs_zc_gr_q*; i=0
while read -r arm seed rd; do
  q=$((i % NQ)); i=$((i + 1))
  echo "zc_rp_${arm}_s${seed}|$rd|model_state_dict.pth|--targets coco_targets_v6c1f.npz --modes T,D" >> jobs_zc_rp_q$q.txt
  echo "zc_gr_${arm}_s${seed}|$rd|--targets coco_targets_v6c1f.npz --modes T,D" >> jobs_zc_gr_q$q.txt
done < zc_runs.txt
pids=(); for q in $(seq 0 $((NQ - 1))); do ( bash run_queue.sh jobs_zc_rp_q$q.txt ${G[$q]} && bash run_gr_queue.sh jobs_zc_gr_q$q.txt ${G[$q]} ) > zc_router_q$q.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
nrp=$(ls out/zc_rp_*.json 2>/dev/null | wc -l); ngr=$(ls out/zc_gr_*.json 2>/dev/null | wc -l)
echo "router readings: router_probe $nrp of 12, router_grounding $ngr of 12 (GPUs ${G[*]:0:$NQ})"
[ "$nrp" -eq 12 ] && [ "$ngr" -eq 12 ] || rc=1
exit $rc
