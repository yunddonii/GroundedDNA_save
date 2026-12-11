#!/usr/bin/env bash
set -uo pipefail
timeout 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/run_vb2d0_score_mutants.py --scratch /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/mutscore3 --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/mutants_vb2d0_score_run3.json 
