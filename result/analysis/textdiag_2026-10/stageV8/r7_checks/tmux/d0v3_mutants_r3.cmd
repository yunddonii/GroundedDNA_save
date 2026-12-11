#!/usr/bin/env bash
set -uo pipefail
timeout 3000 env -u PYTHONPATH /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/run_vb2d0_v3_mutants.py --scratch /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/mut_v3r3 --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/mutants_vb2d0_v3_run3.json 
