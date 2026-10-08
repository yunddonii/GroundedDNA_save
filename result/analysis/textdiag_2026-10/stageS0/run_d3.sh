#!/usr/bin/env bash
# S0 D8e: per-axis S_probe with three image features for one dataset (CPU). Usage: run_d3.sh <ds> <cache_name> <caption_name> <tag>
set -u; cd /home/yschoi/gdna_textdiag || exit 90
ds=$1; cache=$2; cap=$3; tag=$4
C=/data/yschoi/dataset/deephashing/cache; P=/home/yschoi/.conda/envs/dna_hashing/bin/python; S0=result/analysis/textdiag_2026-10/stageS0; rc_all=0
for feat in visual_global clear_mean current_mean; do
  if [ $feat = visual_global ]; then extra=""; else extra="--visual_global_npy /home/yschoi/gdna_cache_dense/${ds}_pooled/${feat}.f16.npy"; fi
  timeout 5400 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 $P result/analysis/textdiag_2026-10/d3_ceilings.py --cache_dir /data/yschoi/groundeddna_cache_v6prov/$cache --caption_file $C/$cap.jsonl --out $S0/d3/${tag}_${feat}.json $extra > $S0/d3/${tag}_${feat}.log 2>&1 &
done
wait
for feat in visual_global clear_mean current_mean; do [ -s $S0/d3/${tag}_${feat}.json ] && echo "$tag $feat ok" || { echo "$tag $feat FAILED"; rc_all=1; }; done
exit $rc_all
