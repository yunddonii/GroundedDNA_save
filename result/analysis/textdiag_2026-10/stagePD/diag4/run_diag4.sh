#!/usr/bin/env bash
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; D=$TD/stagePD/diag4; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
G0=$(awk '$1=="coco" && $2=="S2cK64apG0_N44" {print $3, $4}' $B/eval_runs.txt | sort -n | awk '{print $2}' | tr '\n' ' ')
OFF=$(awk '$1=="coco" && $2=="S2cK64G0OFF_N44" {print $3, $4}' $B/eval_runs.txt | sort -n | awk '{print $2}' | tr '\n' ' ')
rc=0; pids=()
( timeout 3600 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY $TD/stageS0/d7c_router_mass.py --targets $D/targets_gt_second.npz --out $D/routermass_gt_second.json $G0 > $D/routermass_gt_second.log 2>&1 ) & pids+=($!)
( timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=0 GDNA_NUM_SEMANTIC_PARTS=5 $PY $D/gt_pair_lift.py --runs $G0 --out $D/pairlift_K64apG0.json > $D/pairlift_K64apG0.log 2>&1 ) & pids+=($!)
( timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=1 GDNA_NUM_SEMANTIC_PARTS=5 $PY $D/gt_pair_lift.py --runs $OFF --out $D/pairlift_OFF.json > $D/pairlift_OFF.log 2>&1 ) & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "diag4 rc=$rc"; exit "$rc"
