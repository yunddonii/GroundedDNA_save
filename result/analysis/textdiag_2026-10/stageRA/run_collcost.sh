#!/usr/bin/env bash
# Diagnostic A: collision retrieval cost on the 9 v6 base finals + COCO T10W15 x 3 (collision_cost.py under postbio BIOG); control stable == scorer.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/collcost; mkdir -p $O
cp stageRA/collision/jobs.txt $O/jobs.txt
one() { local n=$1 d=$2; [ -s $O/$n.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stageRA/collision_cost.py --result_dir $d --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O
xargs -P 5 -L 1 bash -c 'one "$0" "$1"' < $O/jobs.txt; rc=$?
n=$(ls $O/*_s4[234].json 2>/dev/null | wc -l); c=$(grep -l '"control_stable_equals_scorer": true' $O/*_s4[234].json 2>/dev/null | wc -l)
echo "diagnosed $n of 12; stable == scorer in $c"; [ "$n" -eq 12 ] && [ "$c" -eq 12 ] || rc=1
echo "collcost rc=$rc $(date '+%F %T')"; exit "$rc"
