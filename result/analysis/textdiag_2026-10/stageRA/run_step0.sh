#!/bin/bash
# Step 0 (2026-10-25): top1_diag.py (with the background -> slot 4 target) on the v6 base (V6c1fK64apG0PS N44) and the Stage-S1 COCO runs
# (S1b residual keys, S1d dense keys through the trainable adapter; same image order as the v6c1f cache), seeds 42-44. One job per GPU slot.
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 2
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; i=0; pids=()
for arm in V6c1fK64apG0PS S1b S1d; do for s in 42 43 44; do
  d=$(ls -d /home/yschoi/GroundedDNA/result/2610*+mscoco_setting1_td1_coco_${arm}_N44_s$s+bs* | head -1)
  [ -s "$d/model_state_dict.pth" ] || { echo "missing $d"; continue; }
  g=$((i % 6)); i=$((i + 1))
  ( CUDA_VISIBLE_DEVICES=$g timeout 2400 $PY top1_diag.py --run "$d" --targets coco_targets_v6c1f.npz --out out_step0/top1_${arm}_s$s.json > out_step0/top1_${arm}_s$s.log 2>&1; echo "$arm $s rc=$?" ) & pids+=($!)
  [ $((i % 6)) -eq 0 ] && { for p in "${pids[@]}"; do wait $p; done; pids=(); }
done; done
for p in "${pids[@]}"; do wait $p; done
echo "step0 outputs: $(ls out_step0/top1_*.json 2>/dev/null | wc -l) of 9"
