#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB\ \&\&\ CUDA_VISIBLE_DEVICES=3\ OMP_NUM_THREADS=8\ timeout\ --kill-after=60\ 5400\ env\ -u\ PYTHONPATH\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ build_prefix_cache.py\ --dataset\ mscoco\ --full\ --out_dir\ /home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f_pfx10\ --image_root\ /home/yschoi/remote_data_ailab/MSCOCO\ --workers\ 8 
