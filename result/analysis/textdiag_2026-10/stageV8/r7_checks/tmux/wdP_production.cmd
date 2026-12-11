#!/usr/bin/env bash
set -uo pipefail
env CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/run_production.py --pins /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/PINS_WD.json --out_dir /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/out/prod_W_20261125 --timeout_s 900 
