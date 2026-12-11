#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 3600 /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/vlm_judge.py /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/run1/validity_tasks.jsonl /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/run1/validity_answers.jsonl 0 1 
