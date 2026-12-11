#!/usr/bin/env bash
# Addendum GATE G5: partition gate on the 9 v6 base finals (CPU, 3 at a time); "N of 9".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense
one() { local ds=$1 s=$2 d=$3 CAPF F; case $ds in coco) CAPF=$C/mscoco_clip_tokens_s1_v6c1f/captions_axes_v6r3a.jsonl; F=C_other_object;;
  nus) CAPF=$C/nuswide_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl; F=C_condition;; flickr25k) CAPF=$C/flickr25k_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl; F=C_condition;; esac
  [ -s stageRA/g5/${ds}_base_s$s.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=12 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/gate_g5_partition.py --result_dir $d \
    --caption_file $CAPF --slot2_field $F --out stageRA/g5/${ds}_base_s$s.json > stageRA/g5/${ds}_base_s$s.log 2>&1; }
export -f one; export PY C
xargs -P 3 -L 1 bash -c 'one "$0" "$1" "$2"' < stageRA/codonmap/runs.txt; rc=$?
n=$(ls stageRA/g5/*_base_s4[234].json | wc -l); echo "scored $n of 9"; [ "$n" -eq 9 ] || rc=1; exit $rc
