#!/usr/bin/env bash
set -uo pipefail
env CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 timeout 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/tools/qwen3_axes_v7b.py --dataset flickr25k --split pilot --pilot_n 500 --sample_seed 1 --out_dir /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageAX7/out/pilot_v7b 
