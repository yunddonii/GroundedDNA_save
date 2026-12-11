#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=4 GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 timeout 5400 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageVF/vf_probe.py --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageVF/VF_20261130.json 
