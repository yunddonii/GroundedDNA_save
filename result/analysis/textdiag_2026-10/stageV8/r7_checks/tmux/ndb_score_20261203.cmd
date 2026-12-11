#!/usr/bin/env bash
set -uo pipefail
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 5400 /home/yschoi/.conda/envs/dna_hashing/bin/python -W ignore /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNDB/ndb_score.py --expect-scoring-manifest-sha256 3b3210ea9013adf32f48e78aba20ae6edad549282471a34f7f7f95d4f4f00115 --lane-roots /home/yschoi/gdna_ndb_runs/full/lane0 /home/yschoi/gdna_ndb_runs/full/lane1 /home/yschoi/gdna_ndb_runs/full/lane2 /home/yschoi/gdna_ndb_runs/full/lane3 /home/yschoi/gdna_ndb_runs/full/lane4 /home/yschoi/gdna_ndb_runs/full/lane5 
