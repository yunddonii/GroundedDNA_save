#!/usr/bin/env bash
# Diagnostic B: post-fit centre re-estimation evaluated on the opposite opt_train half (g6c_split.py under postbio BIOG), 9 v6 base finals; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/g6csplit; mkdir -p $O
one() { local ds=$1 s=$2 d=$3 n=$1_base_s$2; [ -s $O/$n.json ] && return 0
  timeout 5400 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stageRA/g6c_split.py --result_dir $d --ds $ds --seed $s --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O
xargs -P 5 -L 1 bash -c 'one "$0" "$1" "$2"' < stageRA/codonmap/runs.txt; rc=$?
n=$(ls $O/*_base_s4[234].json 2>/dev/null | wc -l); echo "diagnosed $n of 9"; [ "$n" -eq 9 ] || rc=1
echo "g6csplit rc=$rc $(date '+%F %T')"; exit "$rc"
