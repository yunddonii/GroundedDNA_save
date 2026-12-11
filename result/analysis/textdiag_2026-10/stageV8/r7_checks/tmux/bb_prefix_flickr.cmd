#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB\ \&\&\ CUDA_VISIBLE_DEVICES=5\ OMP_NUM_THREADS=8\ timeout\ --kill-after=60\ 5400\ env\ -u\ PYTHONPATH\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ build_prefix_cache.py\ --dataset\ flickr25k\ --full\ --out_dir\ /home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f_pfx10\ --workers\ 8 
