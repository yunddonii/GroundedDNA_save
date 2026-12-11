#!/usr/bin/env bash
set -uo pipefail
env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout -k 60 1800 /home/yschoi/.conda/envs/dna_hashing/bin/python -I srb_dna_rescore.py --out out_20261129/SRB_DNA_s42.json 
