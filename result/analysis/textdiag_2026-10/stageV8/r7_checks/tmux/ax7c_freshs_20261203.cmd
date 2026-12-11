#!/usr/bin/env bash
set -uo pipefail
env CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 timeout 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/tools/qwen3_axes_v7c.py --dataset mscoco --split pilot --rows_file /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageAX7/fresh500_coco_rows.json --rows_tag fresh500 --sample_seed 1 --out_dir /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageAX7/out/pilot_v7c 
