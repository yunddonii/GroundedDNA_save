#!/usr/bin/env bash
set -uo pipefail
timeout 3000 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/wx/run_wx_mutants.py --scratch /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/mutwx_v3r2 --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/wx/mutants_wx_v3_run2.json 
