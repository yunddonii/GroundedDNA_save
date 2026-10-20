#!/usr/bin/env bash
# Run offline-student jobs sequentially on ONE GPU (addendum D). Usage: run_offline_queue.sh <gpu> <bundle dir> <timeout_s> <jobs file> <stride> <offset>
# Each job line: "<base run> <variant> <out dir> <ds> <arm> <seed>". Records "<rc>|<arm>_s<seed>" in <bundle>/offline_cells_h.txt and, on rc 0,
# "<ds> <arm> <seed> <out dir>" in <bundle>/offline_runs_h.txt; the job log goes to <bundle>/offline_logs/<arm>_s<seed>.log. Exits 1 if any job failed.
set -u
GPU=$1; B=$2; TMO=$3; JOBS=$4; STRIDE=$5; OFF=$6
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; SC=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD/offline_student.py
mkdir -p $B/offline_logs; rc_all=0; i=0
while read -r base v out ds arm seed; do
  [ -z "$base" ] && continue
  if [ $(( i % STRIDE )) -ne "$OFF" ]; then i=$((i+1)); continue; fi; i=$((i+1))
  if [ -s "$out/model_state_dict.pth" ] && [ -s "$out/offline_student.json" ]; then echo "$arm s$seed skip (exists)"; continue; fi
  echo "=== $arm s$seed start $(date '+%F %T') gpu=$GPU"
  ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 "$TMO" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$GPU" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=4 \
      $PY $SC --base_run "$base" --variant "$v" --out_dir "$out" --seed "$seed" ) > "$B/offline_logs/${arm}_s${seed}.log" 2>&1
  rc=$?
  ( flock 9; echo "$rc|${arm}_s${seed}" >> "$B/offline_cells_h.txt" ) 9>"$B/.lock_offh"
  if [ "$rc" -eq 0 ]; then ( flock 9; echo "$ds $arm $seed $out" >> "$B/offline_runs_h.txt" ) 9>"$B/.lock_offh"; else rc_all=1; fi
  echo "=== $arm s$seed rc=$rc $(date '+%F %T')"
done < "$JOBS"
exit "$rc_all"
