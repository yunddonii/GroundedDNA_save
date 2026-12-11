#!/usr/bin/env bash
# Tier A seeds 43 / 44 (seed 42 done as the one-cell check). Exit status = first failing seed's status.
set -u; cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTA || exit 90; frc=0
for s in 43 44; do
  R="/home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s${s}+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044"
  timeout 3600 env -u PYTHONPATH TIERA_WT=/data/yschoi/tiera_snapshot_20261119 CUDA_VISIBLE_DEVICES=5 GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=4 \
    /home/yschoi/.conda/envs/dna_hashing/bin/python tiera_eval.py --run_dir "$R" --seed $s --out out/tiera_s$s.json > out/tiera_s$s.log 2>&1
  rc=$?; echo "seed $s rc=$rc"; [ $rc -ne 0 ] && [ $frc -eq 0 ] && frc=$rc
done
exit $frc
