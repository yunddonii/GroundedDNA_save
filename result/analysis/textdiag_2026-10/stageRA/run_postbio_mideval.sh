#!/usr/bin/env bash
# Addendum PB: val mAP@R / unique of the v6 base finals on the bio-projected codes (current DP = BIO, global-first = BIOG), CPU, bounded pool.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; O=stageRA/postbio/mideval
: > $O/jobs.txt
for spec in "coco|mscoco_setting1_td1_coco|V6c1fK64apG0PS|44" "nus|nuswide_setting1_td1_nus|V6fK64apG0PS|9" "flickr25k|flickr25k_setting1_td1_flickr|V6fK64apG0PS|9"; do
  IFS='|' read -r ds pre arm N <<< "$spec"
  for s in 42 43 44; do d=$(ls -d $R/*+${pre}_${arm}_N${N}_s${s}+bs+64+e+60+proj_lr+0.001)/epoch_ckpt/$(printf e%03d $N)
    for m in BIO BIOG; do echo "$m $d ${ds}_base_s$s" >> $O/jobs.txt; done; done; done
one() { local m=$1 d=$2 n=$3; [ -s stageRA/postbio/mideval/${n}_$m.json ] && return 0
  timeout 7200 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode $m -- \
    stagePD/offline_mideval.py --result_dir $d --out stageRA/postbio/mideval/${n}_$m.json > stageRA/postbio/mideval/${n}_$m.log 2>&1; }
export -f one; export PY
xargs -P 16 -L 1 bash -c 'one "$0" "$1" "$2"' < $O/jobs.txt; rc=$?
n=$(ls $O/*_base_s4[234]_BIO.json $O/*_base_s4[234]_BIOG.json 2>/dev/null | wc -l); echo "scored $n of 18"; [ "$n" -eq 18 ] || rc=1
exit $rc
