#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=60 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2_focus3.py /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/t2focus3 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/mutants_t2_focus3_20261130.json 
