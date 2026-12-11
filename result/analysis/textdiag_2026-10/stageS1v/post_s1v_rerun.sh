#!/usr/bin/env bash
# S1v: post-processing of the re-run of the three COCO N44 cells (rules: stageS1v/PREREGISTRATION.md, unchanged).
# The first attempts were killed at the 7,200 s cell limit (rc 124) while sharing GPUs 3-5 with the S2 caption generation;
# their logs are in <bundle>/killed_timeout/ (best copies deleted, killed_timeout_manifest.tsv). Re-run 2026-10-09 22:10 with
# the same command files, one cell per idle GPU, 10,800 s limit (queues s1v_rA0-2).
# Bounded wait, then the same scoring as post_s1v.sh (the batch runners skip runs already scored, so only the new runs are
# scored), slot structure of the three new runs merged with the 15 earlier ones, summary, pruning of best copies of finished
# S1v runs, bundle copies, source-digest re-check. Exit 1 on any failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS1v
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
rc=0; t0=$(date +%s)
for q in s1v_rA0 s1v_rA1 s1v_rA2; do
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 12600 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi
    sleep 30
  done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "queue $q rc != 0"; rc=1; }
done
n44=$(awk '$1=="coco" && $2=="S1v_N44"' $B/eval_runs.txt | wc -l)
echo "COCO N44 S1v runs in eval_runs.txt: $n44"; [ "$n44" -eq 3 ] || rc=1
bash $S/score_s1v.sh $B/eval_runs.txt || rc=1
awk '$1=="coco" && $2=="S1v_N44" {print $4}' $B/eval_runs.txt > $S/lists/ss_rerun
split -n l/3 -d $S/lists/ss_rerun $S/lists/ss_rerun_part_
pids=()
for p in $S/lists/ss_rerun_part_0*; do
  case "$p" in *.json|*.log) continue;; esac
  nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 \
    $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY - <<'PYEOF' || rc=1
import glob, json
L = "result/analysis/textdiag_2026-10/stageS1v/lists/"
R = {}
for p in sorted(glob.glob(L + "ss_part_0*.json")) + sorted(glob.glob(L + "ss_rerun_part_0*.json")):
    R.update(json.load(open(p)))
json.dump(R, open("result/analysis/textdiag_2026-10/stageS1v/slot_structure_s1v.json", "w"), indent=1)
print(len(R), "S1v runs in slot structure")
if len(R) != 18:
    raise SystemExit(1)
PYEOF
$PY $S/summarize_s1v.py > $S/summarize_s1v.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_s1v_rerun.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/a3v2 $B/d4d6 $B/d7c
cp $S/a3v2/*.json $B/a3v2/ 2>/dev/null; cp $S/d4d6/*.json $B/d4d6/ 2>/dev/null; cp $S/d7c/*.json $B/d7c/ 2>/dev/null
cp $S/SUMMARY.md $S/summary_s1v.json $S/summarize_s1v.log $S/slot_structure_s1v.json $S/prune_manifest_s1v_rerun.tsv \
   $S/killed_timeout_manifest.tsv $S/post_s1v_rerun.sh $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged after the re-run: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_s1v_rerun rc=$rc $(date '+%F %T')"
exit "$rc"
