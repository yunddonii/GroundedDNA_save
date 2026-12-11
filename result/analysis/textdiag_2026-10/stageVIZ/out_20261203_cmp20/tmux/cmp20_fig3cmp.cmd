#!/usr/bin/env bash
set -uo pipefail
env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 /home/yschoi/.conda/envs/dna_hashing/bin/python -B /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageVIZ/fig3cmp.py 
