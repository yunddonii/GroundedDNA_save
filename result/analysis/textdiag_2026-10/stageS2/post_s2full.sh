#!/usr/bin/env bash
# After the full v3 caption generation: bounded wait, then per dataset (1) build the S2 cache variant with its whitening
# and positive controls, (2) the pilot gates on the full caption set (reported). No training. Exit 1 on any failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS2; O=/home/yschoi/gdna_textdiag/cache_eval/s2_full
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
rc=0; t0=$(date +%s)
for ds in mscoco nuswide flickr25k; do
  until grep -q '^rc=' "$RUNS/s2_full_$ds.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 18000 ]; then echo "TIMEOUT waiting for s2_full_$ds"; rc=1; break; fi
    sleep 30
  done
  grep -q '^rc=0' "$RUNS/s2_full_$ds.status" 2>/dev/null || { echo "s2_full_$ds rc != 0"; rc=1; continue; }
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 GDNA_NUM_SEMANTIC_PARTS=5 $PY $S/build_s2cap_cache.py --dataset $ds \
    --captions $O/${ds}_s2v3_full.shard0of1.jsonl --version v3 > $S/build_s2cap_$ds.log 2>&1 || { echo "build $ds failed"; rc=1; }
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 $PY $S/validate_pilot.py --dataset $ds --pilot $O/${ds}_s2v3_full.shard0of1.jsonl \
    --out $S/full_gates_$ds.json > $S/full_gates_$ds.log 2>&1 || { echo "full gates $ds failed"; rc=1; }
  echo "$ds done rc_so_far=$rc $(date '+%F %T')"
done
echo "post_s2full rc=$rc $(date '+%F %T')"
exit "$rc"
