#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=60 5400 /home/yschoi/.conda/envs/dna_hashing/bin/python -I -B /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/cleanup_20261211/execute.py a4d5759dcc37437a5511a8f61755ca1e5446459214623feea790f132b4517160 
