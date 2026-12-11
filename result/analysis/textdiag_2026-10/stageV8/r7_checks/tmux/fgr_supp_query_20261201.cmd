#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 1800 /home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/vlm_judge.py /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/supp_query/query_tasks.jsonl /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real/supp_query/query_answers.jsonl 0 1 
