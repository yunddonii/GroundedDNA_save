#!/usr/bin/env bash
# Amendment S-2 (COCO): wait for the two r2 generation jobs, clean the lists (option b), score axes_v6r2b (gates) and axes_v6r2 (reference),
# then the person checks for r1 / r2 / r2b.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
V=result/analysis/textdiag_2026-10/stageV6; RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="
rc=0; t0=$(date +%s)
for j in v6r2_coco v6r2_coco_s1; do
  until grep -q '^rc=' "$RUNS/$j.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 5400 ] && { echo "TIMEOUT $j"; exit 1; }; sleep 30; done
  grep -q '^rc=0' "$RUNS/$j.status" || { echo "$j rc != 0"; rc=1; }
done
for s in pilot pilot_samp1; do
  n=$(wc -l < $V/pilot/mscoco_axes_v6r2_$s.shard0of1.jsonl 2>/dev/null || echo 0); echo "r2 $s rows $n"; [ "$n" -eq 500 ] || rc=1
done
[ $rc -eq 0 ] || { echo "generation incomplete; eval not run"; exit 1; }
for s in pilot pilot_samp1; do $PY $V/clean_coco_list.py $V/pilot/mscoco_axes_v6r2_$s.shard0of1.jsonl $V/pilot/mscoco_axes_v6r2b_$s.shard0of1.jsonl || rc=1; done
( $ENVR timeout 2400 $PY $V/pilot_v6_eval.py --dataset coco --dir $V/pilot --tag axes_v6r2b --out $V/eval_r2b_coco.json > $V/eval_r2b_coco.log 2>&1; echo "eval r2b rc=$?" ) &
( $ENVR timeout 2400 $PY $V/pilot_v6_eval.py --dataset coco --dir $V/pilot --tag axes_v6r2 --out $V/eval_r2_coco.json > $V/eval_r2_coco.log 2>&1; echo "eval r2 rc=$?" ) &
( $ENVR timeout 2400 $PY $V/s2_person_checks.py --dir $V/pilot --tags axes_v6r1,axes_v6r2,axes_v6r2b --out $V/person_checks_r2.json > $V/person_checks_r2.log 2>&1; echo "person rc=$?" ) &
wait
for f in eval_r2b_coco.json eval_r2_coco.json person_checks_r2.json; do [ -s $V/$f ] || { echo "missing $f"; rc=1; }; done
echo "outputs: $(ls $V/eval_r2b_coco.json $V/eval_r2_coco.json $V/person_checks_r2.json 2>/dev/null | wc -l) of 3"
exit "$rc"
