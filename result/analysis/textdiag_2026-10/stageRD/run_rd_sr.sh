#!/usr/bin/env bash
# canonical SR scoring of the harness S / T codes (COCO / NUS x seeds 42 43 44), baseline S; exit = number of failures
set -u; TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=$TD/stageRD/out
mkdir -p $O/sr_score; fail=0
for ds in coco nus; do for s in 42 43 44; do $PY $TD/stageRD/rd_to_sr.py $ds $s || exit 9; done; done
pids=()
for ds in coco nus; do for s in 42 43 44; do
  ( timeout --kill-after=60 3600 env -u PYTHONPATH OMP_NUM_THREADS=4 $PY -I $TD/stageSR/sr_score.py --dataset $ds --codes S_s$s=$O/sr_codes/S_${ds}_s$s.npz \
      --codes T_s$s=$O/sr_codes/T_${ds}_s$s.npz --baseline S_s$s --out $O/sr_score/${ds}_T_vs_S_s$s.json > $O/sr_score/${ds}_T_vs_S_s$s.log 2>&1; r=$?; echo "$ds s$s rc=$r"; exit $r ) & pids+=($!)
done; done
for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done; exit $fail
