#!/usr/bin/env bash
# Addendum BP-REPROJ: all 81 baseline cells (9 methods x Flickr25K / NUS-WIDE / MS-COCO x s42-44), read-only on the matrix, CPU pool of 16;
# ends with "N of 81" and the control count. Exits non-zero if any cell is missing or fails a control.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
M=/data/yschoi/gdna_p4baseline/result_baseline/p0_matrix_seeds42-43-44_author_fixed_30b_reseal20260917; O=stageRA/baseline_reproj; mkdir -p $O
: > $O/jobs.txt; for c in $(ls $M | grep -v cifar10); do echo "$c $(ls -d $M/$c/attempt_*/*/*_dnaeval)" >> $O/jobs.txt; done
one() { [ -s stageRA/baseline_reproj/$1.json ] && return 0
  timeout 7200 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= /home/yschoi/.conda/envs/dna_hashing/bin/python stageRA/reproject_baselines.py \
    --cell "$2" --out stageRA/baseline_reproj/$1.json > stageRA/baseline_reproj/$1.log 2>&1; }
export -f one
xargs -P 16 -L 1 bash -c 'one "$0" "$1"' < $O/jobs.txt; rc=$?
n=$(ls $O/u0_*.json | wc -l); ok=$(grep -l '"control_post": true' $O/u0_*.json | xargs grep -l '"control_pre": true' | wc -l)
echo "scored $n of 81; both controls hold in $ok"; [ "$n" -eq 81 ] && [ "$ok" -eq 81 ] || rc=1
exit $rc
