#!/usr/bin/env bash
# stageSI runner (PREREGISTRATION_SI.md): plan (CPU, 3 streams) + codes (GPU 0-5) -> si_check.py once. No retry.
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSI; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/batches
export GDNA_NUM_SEMANTIC_PARTS=5 PYTHONHASHSEED=0
cd "$D" && mkdir -p out logs || exit 3
run_of() {  # ds seed
  case "$1" in
    coco) ls -d $R/*mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59_s$2+* ;;
    nus) ls -d $R/*nuswide_setting1_td1_nus_V6fK64apG0PSBU0_N59_s$2+* ;;
    flickr) ls -d $R/*flickr25k_setting1_td1_flickr_V6fK64apG0PSBU0_N59_s$2+* ;;
  esac
}
bf() { case "$1" in coco) echo $B/coco.json;; nus) echo $B/nus.json;; flickr) echo $B/flickr25k.json;; esac; }
plan_stream() {  # ds epochs...
  local ds=$1; shift; local run; run=$(run_of $ds 42) || return 9
  for e in "$@"; do
    local E=$(printf %03d $e)
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 timeout --kill-after=60 3600 $PY -B si_diag.py plan --ckpt_dir "$run/epoch_ckpt/e$E" --epoch $e \
      --batches "$(bf $ds)" --out out/plan_${ds}_s42_e$E.json > logs/plan_${ds}_e$E.log 2>&1; local rc=$?
    echo "plan $ds e$E rc=$rc"; [ $rc -eq 0 ] || return $rc
  done
}
codes_gpu() {  # gpu "ds:seed:tag:epoch ..."
  local g=$1; shift
  for it in "$@"; do
    IFS=: read ds s tag e <<< "$it"; local run; run=$(run_of $ds $s) || return 9
    local E=$(printf %03d $e)
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 timeout --kill-after=60 1800 $PY -B si_diag.py codes --ckpt_dir "$run/epoch_ckpt/e$E" \
      --iters 20,10,50,200 --out_dir out/codes_${ds}_s${s}_$tag > logs/codes_${ds}_s${s}_$tag.log 2>&1; local rc=$?
    echo "codes $ds s$s $tag e$E gpu$g rc=$rc"; [ $rc -eq 0 ] || return $rc
  done
}
date '+start %F %T'
pids=()
plan_stream coco 4 44 59 & pids+=($!)
plan_stream nus 4 9 59 & pids+=($!)
plan_stream flickr 4 9 59 & pids+=($!)
codes_gpu 0 coco:42:P:44 coco:42:L:59 nus:42:P:9 & pids+=($!)
codes_gpu 1 coco:43:P:44 coco:43:L:59 nus:43:P:9 & pids+=($!)
codes_gpu 2 coco:44:P:44 coco:44:L:59 nus:44:P:9 & pids+=($!)
codes_gpu 3 nus:42:L:59 flickr:42:P:9 flickr:42:L:59 & pids+=($!)
codes_gpu 4 nus:43:L:59 flickr:43:P:9 flickr:43:L:59 & pids+=($!)
codes_gpu 5 nus:44:L:59 flickr:44:P:9 flickr:44:L:59 & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
date '+streams done %F %T'; echo "streams fail=$fail"
$PY -B si_check.py; rc=$?
echo "si_check rc=$rc"; date '+end %F %T'
[ $fail -eq 0 ] && exit $rc || exit 10
