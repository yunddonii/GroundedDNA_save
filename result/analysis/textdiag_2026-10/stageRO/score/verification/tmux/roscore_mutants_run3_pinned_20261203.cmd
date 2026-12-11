#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=60 3000 /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score/verification/run_roscore_mutants.py /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/ro/mutants3 /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/ro/MUTANTS_ROSCORE_20261203_run3_pinned.json 
