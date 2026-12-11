#!/usr/bin/env bash
# axes_v6 pilot (addendum S): wait for the six generation jobs, check each wrote 500 rows, then run pilot_v6_eval.py per dataset (CPU).
set -u
cd /home/yschoi/gdna_textdiag || exit 90
V=result/analysis/textdiag_2026-10/stageV6; RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
TAG=${1:-axes_v6}; JP=${2:-v6p}; SUF=${3:-}   # amendment S-1: run_eval_v6.sh axes_v6r1 v6r1 _r1
rc=0; t0=$(date +%s)
for j in ${JP}_nus ${JP}_nus_s1 ${JP}_flickr ${JP}_flickr_s1 ${JP}_coco ${JP}_coco_s1; do
  until grep -q '^rc=' "$RUNS/$j.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "TIMEOUT $j"; exit 1; }; sleep 30; done
  grep -q '^rc=0' "$RUNS/$j.status" || { echo "$j rc != 0"; rc=1; }
done
for f in nuswide flickr25k mscoco; do for s in pilot pilot_samp1; do
  n=$(wc -l < $V/pilot/${f}_${TAG}_${s}.shard0of1.jsonl 2>/dev/null || echo 0); echo "$f $s rows $n"; [ "$n" -eq 500 ] || rc=1
done; done
[ $rc -eq 0 ] || { echo "generation incomplete; eval not run"; exit 1; }
for ds in nus flickr coco; do
  ( env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= timeout 2400 nice -n 10 $PY $V/pilot_v6_eval.py --dataset $ds --dir $V/pilot --tag $TAG --out $V/eval${SUF}_$ds.json > $V/eval${SUF}_$ds.log 2>&1; echo "eval $ds rc=$?" ) &
done
wait
for ds in nus flickr coco; do [ -s $V/eval${SUF}_$ds.json ] || { echo "missing eval${SUF}_$ds.json"; rc=1; }; done
echo "evals written: $(ls $V/eval${SUF}_{nus,flickr,coco}.json 2>/dev/null | wc -l) of 3"
exit "$rc"
