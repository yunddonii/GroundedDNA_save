#!/usr/bin/env bash
# usage: run_scs_queue.sh <runs file "arm seed rundir"> <gpu> <prefix>  -- Slot CLIPScore on each run's final checkpoint (modes D,T);
# per-job timeout 1800 s; skips existing outputs; exits non-zero if any job failed.
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 2
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; fail=0
while read -r arm seed rd; do
  [ -z "$arm" ] && continue; n=out_scs/${3}_${arm}_s${seed}
  if [ -s "$n.json" ]; then echo "skip $n"; continue; fi
  echo "[$(date -u +%FT%TZ)] start $n"
  env -u PYTHONPATH GDNA_NUM_SEMANTIC_PARTS=5 GDNA_SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028 CUDA_VISIBLE_DEVICES=$2 \
    timeout 1800 $PY slot_clipscore.py score --run "$rd" --scorer out_scs/scorer_coco_v6c1f.npz --modes D,T --out "$n.json" > "$n.log" 2>&1
  rc=$?; echo "[$(date -u +%FT%TZ)] end $n rc=$rc"; [ $rc -ne 0 ] && fail=1
done < "$1"
exit $fail
