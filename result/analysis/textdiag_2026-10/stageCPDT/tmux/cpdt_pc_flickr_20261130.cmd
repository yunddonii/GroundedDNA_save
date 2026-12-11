#!/usr/bin/env bash
set -uo pipefail
env -u PYTHONPATH CUDA_VISIBLE_DEVICES=5 GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 timeout -k 60 2400 /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/remote_test_codes.py --mode pc --run /home/yschoi/GroundedDNA/result/261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009 --out /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/pc/pc_flickr_cpdxb_s42_e009.json 
