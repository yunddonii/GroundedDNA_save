#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= nice -n 10 timeout 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLDC/ldc.py --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLDC/LDC_20261130.json 
