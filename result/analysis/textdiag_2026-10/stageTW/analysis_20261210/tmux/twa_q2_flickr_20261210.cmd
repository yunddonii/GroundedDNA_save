#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=30 3600 env -u PYTHONPATH OMP_NUM_THREADS=8 /home/yschoi/.conda/envs/dna_hashing/bin/python -I -B /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/analysis_20261210/q2_flickr_rescore.py /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/analysis_20261210/out_q2 
