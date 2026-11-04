#!/usr/bin/env bash
# Addendum LAMD (2026-10-31): val mAP@R / unique on the global-first DNA (postbio_score.py --mode BIOG around offline_mideval.py, the same scorer as the
# base's stageRA/postbio/mideval/*_BIOG.json) for the 27 LAM finals, so that base / LAM / LAMD candidates are compared the same way; CPU; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/postbio/mideval_lam; mkdir -p $O
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
one() { local ds=$1 d=$2 n; n=$(name "$d"); [ -s $O/${n}_BIOG.json ] && return 0
  timeout 7200 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stagePD/offline_mideval.py --result_dir $d --out $O/${n}_BIOG.json > $O/${n}_BIOG.log 2>&1; }
export -f one name; export PY O
xargs -P 9 -L 1 bash -c 'one "$0" "$1"' < stageV6/vlam_lists/finals.txt; rc=$?
n=$(ls $O/*_BIOG.json 2>/dev/null | wc -l); echo "scored $n of 27"; [ "$n" -eq 27 ] || rc=1
f=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/*_BIOG.log 2>/dev/null | wc -l); echo "logs where BIOG never applied: $f"; [ "$f" -eq 0 ] || rc=1
echo "mideval_biog_lam rc=$rc $(date '+%F %T')"; exit "$rc"
