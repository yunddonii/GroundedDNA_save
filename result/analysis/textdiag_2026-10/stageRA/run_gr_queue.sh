#!/bin/bash
# usage: run_gr_queue.sh <jobs file> <gpu index>; one router_grounding.py call per line "name|run|extra args"; per-job timeout 1800 s.
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 2
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; fail=0
while IFS='|' read -r name run extra; do
  [ -z "$name" ] && continue
  if [ -s "out/$name.json" ]; then echo "skip $name"; continue; fi
  echo "[$(date -u +%FT%TZ)] start $name"
  CUDA_VISIBLE_DEVICES=$2 timeout 1800 $PY router_grounding.py --run "$run" $extra --n 1000 --out "out/$name.json" > "out/$name.log" 2>&1
  rc=$?; echo "[$(date -u +%FT%TZ)] end $name rc=$rc"; [ $rc -ne 0 ] && fail=1
done < "$1"
exit $fail
