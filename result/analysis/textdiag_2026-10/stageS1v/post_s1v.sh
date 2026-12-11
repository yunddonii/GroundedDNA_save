#!/usr/bin/env bash
# S1v post-processing (rules: stageS1v/PREREGISTRATION.md). Bounded wait for the S1v queues, then: scoring (same tools as
# S1), slot structure of the S1v runs, summary, pruning of the best-checkpoint copies of the FINISHED S1v runs (user order
# 2026-10-09; final checkpoints and logs stay), copies to the bundle, source-digest re-check. Exit 1 on any failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS1v
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
rc=0; t0=$(date +%s)
for q in s1v_smoke s1v_qA0 s1v_qA1 s1v_qA2 s1v_qA3 s1v_qA4 s1v_qA5 s1v_qB0 s1v_qB1 s1v_qB2; do
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 18000 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi
    sleep 30
  done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "queue $q rc != 0"; rc=1; }
done
bash $S/score_s1v.sh $B/eval_runs.txt || rc=1
awk '$2 ~ /^S1v_N/ {print $4}' $B/eval_runs.txt > $S/lists/s1v_runs.txt
split -n l/4 -d $S/lists/s1v_runs.txt $S/lists/ss_part_
pids=()
for p in $S/lists/ss_part_0*; do
  nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 \
    $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY - <<'PYEOF' || rc=1
import glob, json
R = {}
for p in sorted(glob.glob("result/analysis/textdiag_2026-10/stageS1v/lists/ss_part_0*.json")):
    R.update(json.load(open(p)))
json.dump(R, open("result/analysis/textdiag_2026-10/stageS1v/slot_structure_s1v.json", "w"), indent=1)
print(len(R), "S1v runs in slot structure")
PYEOF
$PY $S/summarize_s1v.py > $S/summarize_s1v.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_s1v.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/a3v2 $B/d4d6 $B/d7c
cp $S/a3v2/*.json $B/a3v2/ 2>/dev/null; cp $S/d4d6/*.json $B/d4d6/ 2>/dev/null; cp $S/d7c/*.json $B/d7c/ 2>/dev/null
cp $S/SUMMARY.md $S/summary_s1v.json $S/summarize_s1v.log $S/slot_structure_s1v.json $S/prune_manifest_s1v.tsv $S/score_s1v.sh $S/summarize_s1v.py $S/post_s1v.sh $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged after the batch: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_s1v rc=$rc $(date '+%F %T')"
exit "$rc"
