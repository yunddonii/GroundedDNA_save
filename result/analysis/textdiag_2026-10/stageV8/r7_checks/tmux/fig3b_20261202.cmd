#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 timeout -k 60 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageVIZ/fig3b.py /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageVIZ/out_20261202_fig3b 
