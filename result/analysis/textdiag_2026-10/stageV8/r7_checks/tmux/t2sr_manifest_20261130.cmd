#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=60 3600 env OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score/t2sr_manifest.py --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score/t2sr_manifest.json 
