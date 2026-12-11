#!/usr/bin/env bash
# stageED0 runner: 18 CURRENT-BU0 checkpoints (s42-44 x P/L x 3 datasets), 3 CPU streams (one per dataset), timeout 3600 s each,
# no retry; then table_ed0.py once. Exit = 0 only if 18/18 outputs and the table were written.
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageED0; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; WD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
cd "$D" || exit 3
run_of() {
  case "$1" in
    coco) ls -d $R/*mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59_s$2+* ;;
    nus) ls -d $R/*nuswide_setting1_td1_nus_V6fK64apG0PSBU0_N59_s$2+* ;;
    flickr) ls -d $R/*flickr25k_setting1_td1_flickr_V6fK64apG0PSBU0_N59_s$2+* ;;
  esac
}
bf() { case "$1" in coco) echo $WD/batches/coco.json;; nus) echo $WD/batches/nus.json;; flickr) echo $WD/batches/flickr25k.json;; esac; }
pe() { case "$1" in coco) echo 44;; *) echo 9;; esac; }
date '+start %F %T'
stream() {
  local ds=$1 s e E run n
  for s in 42 43 44; do
    n=$(run_of $ds $s | wc -l); [ "$n" -eq 1 ] || { echo "$ds s$s: $n run dirs"; return 9; }
    run=$(run_of $ds $s)
    for e in $(pe $ds) 59; do
      E=$(printf %03d $e)
      timeout --kill-after=60 3600 $PY -B ed0.py --ckpt_dir "$run/epoch_ckpt/e$E" --epoch $e --batches "$(bf $ds)" \
        --out out/ed0_${ds}_s${s}_e$E.json > logs/ed0_${ds}_s${s}_e$E.log 2>&1; local rc=$?
      echo "ed0 $ds s$s e$E rc=$rc $(date +%T)"; [ $rc -eq 0 ] || return $rc
    done
  done
}
pids=()
stream coco & pids+=($!)
stream nus & pids+=($!)
stream flickr & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
n=$(ls out/ed0_*_s4[234]_e*.json 2>/dev/null | wc -l)
echo "ed0 outputs $n of 18; fail=$fail"
[ $fail -eq 0 ] && [ "$n" -eq 18 ] || { date '+end %F %T'; exit 10; }
$PY -B table_ed0.py; rc=$?
echo "table rc=$rc"; date '+end %F %T'
exit $rc
