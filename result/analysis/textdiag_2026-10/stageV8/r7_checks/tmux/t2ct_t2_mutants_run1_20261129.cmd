#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=60 14400 /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2_mutants.py /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/t2mut_run1 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/mutants_t2_run1.json 
