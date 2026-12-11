#!/usr/bin/env bash
set -uo pipefail
timeout 6000 env -u PYTHONPATH -u SR_SRC /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/run_srb_mutants.py --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/mutants_srb_run4.json --basetemp /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/pyt/mut4 
