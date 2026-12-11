#!/usr/bin/env bash
# stageQD runner: (1) real-trainer fidelity harness on BU0 Flickr s42 e009 + wdiag fidelity comparison (gate),
# (2) only if (1) passes: qdgrad.py on 9 BU0 seed-42 checkpoints (COCO e004/e044/e059, NUS and Flickr e004/e009/e059),
# 8 fixed opt-train batches each, 3 CPU streams. No retry. Exit = first failing status.
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageQD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; WD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD
C=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLRM/cmds
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
cd "$D" && mkdir -p out records logs || exit 3
run_of() {
  case "$1" in
    coco) ls -d $R/*mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59_s42+* ;;
    nus) ls -d $R/*nuswide_setting1_td1_nus_V6fK64apG0PSBU0_N59_s42+* ;;
    flickr) ls -d $R/*flickr25k_setting1_td1_flickr_V6fK64apG0PSBU0_N59_s42+* ;;
  esac
}
bf() { case "$1" in coco) echo $WD/batches/coco.json;; nus) echo $WD/batches/nus.json;; flickr) echo $WD/batches/flickr25k.json;; esac; }
date '+start %F %T'
FR=$(run_of flickr) || exit 9
CK="$FR/epoch_ckpt/e009"
REC=$D/records/bu0_flickr_s42_e009.pt
timeout --kill-after=60 3000 $PY -B $D/fidelity_harness.py --cmd_file $C/td1_flickr_V6fK64apG0PSBU0_N59_s42.cmd --ckpt_dir "$CK" \
  --epoch 9 --out "$REC" > logs/harness_flickr_e009.log 2>&1; rc=$?
echo "harness rc=$rc"; date '+%F %T'
[ $rc -eq 0 ] || exit 11
timeout --kill-after=60 3000 $PY -B $WD/wdiag.py fidelity --record "$REC" --ckpt_dir "$CK" --epoch 9 \
  --out $D/out/fidelity_bu0_flickr_s42_e009.json > logs/fidelity_flickr_e009.log 2>&1; rc=$?
echo "fidelity rc=$rc"; date '+%F %T'
[ $rc -eq 0 ] || exit 12
stream() {
  local ds=$1; shift; local run; run=$(run_of $ds) || return 9
  for e in "$@"; do
    local E=$(printf %03d $e)
    timeout --kill-after=60 1800 $PY -B qdgrad.py --ckpt_dir "$run/epoch_ckpt/e$E" --epoch $e --batches "$(bf $ds)" \
      --out out/qd_${ds}_s42_e$E.json > logs/qd_${ds}_e$E.log 2>&1; local rc=$?
    echo "qd $ds e$E rc=$rc"; [ $rc -eq 0 ] || return $rc
  done
}
pids=()
stream coco 4 44 59 & pids+=($!)
stream nus 4 9 59 & pids+=($!)
stream flickr 4 9 59 & pids+=($!)
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
n=$(ls out/qd_*_s42_e*.json 2>/dev/null | wc -l)
echo "qd outputs $n of 9; fail=$fail"; date '+end %F %T'
[ $fail -eq 0 ] && [ "$n" -eq 9 ] && exit 0 || exit 10
