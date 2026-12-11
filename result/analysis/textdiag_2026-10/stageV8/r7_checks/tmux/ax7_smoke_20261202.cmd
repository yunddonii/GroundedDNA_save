#!/usr/bin/env bash
set -uo pipefail
env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 timeout 1200 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/tools/qwen3_axes_v7.py --dataset mscoco --split pilot --pilot_n 16 --out_dir /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageAX7/out/smoke 
