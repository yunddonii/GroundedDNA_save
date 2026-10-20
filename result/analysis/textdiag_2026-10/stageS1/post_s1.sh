#!/usr/bin/env bash
# After the S1 batch: phase 1 waits for the six B queues (NUS + Flickr) and scores what has finished; phase 2 waits
# for the six A queues (MS-COCO), scores the rest, then writes the summary and copies it to the bundle.
# Every wait is bounded. Exit status = 1 if any queue or scoring step failed. Usage: post_s1.sh
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S1=$TD/stageS1
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
rc=0
wait_queues() {  # $1 = A|B, $2 = max seconds
  local t0; t0=$(date +%s)
  for g in 0 1 2 3 4 5; do
    until grep -q '^rc=' "$RUNS/s1_q$1$g.status" 2>/dev/null; do
      if [ $(( $(date +%s) - t0 )) -gt "$2" ]; then echo "TIMEOUT waiting for s1_q$1$g"; return 1; fi
      sleep 30
    done
    grep -q '^rc=0' "$RUNS/s1_q$1$g.status" || { echo "queue s1_q$1$g rc != 0"; rc=1; }
  done
  return 0
}
echo "phase 1: waiting for B queues $(date '+%F %T')"
wait_queues B 10800 || rc=1
bash $S1/score_s1.sh $B/eval_runs.txt || rc=1
echo "phase 2: waiting for A queues $(date '+%F %T')"
wait_queues A 21600 || rc=1
bash $S1/score_s1.sh $B/eval_runs.txt || rc=1
$PY $S1/summarize_s1.py --eval_runs $B/eval_runs.txt > $S1/summarize_s1.log 2>&1 || rc=1
cp $S1/SUMMARY.md $S1/summary_s1.json $S1/summarize_s1.log $B/ 2>/dev/null
( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet $S1/SOURCE_DIGESTS.txt > $S1/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged after the batch: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S1/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S1/source_digest_recheck.txt $B/
echo "post_s1 rc=$rc $(date '+%F %T')"
exit "$rc"
