#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH timeout -k 60 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python -I run_t2c_mutants.py observe /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2C/mutants_t2c_observe_run3.json 
