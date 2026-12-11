#!/usr/bin/env bash
# S0 D8e: pooled dense/current/global features for the train rows of the three caches (GPU 1).
set -u; S0=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageS0; rc_all=0
for ds in mscoco flickr25k nuswide; do
  timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=1 /home/yschoi/.conda/envs/dna_hashing/bin/python $S0/extract_pooled.py --dataset $ds --out_dir /home/yschoi/gdna_cache_dense/${ds}_pooled > $S0/pooled_$ds.log 2>&1
  rc=$?; echo "$ds rc=$rc"; [ $rc -eq 0 ] || rc_all=1
done; exit $rc_all
