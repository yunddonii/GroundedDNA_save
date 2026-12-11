#!/usr/bin/env bash
# (2026-11-23, stage V8 R7) slot-redundancy readings, separate from run_step.sh's five scorers (run_null_stats.sh precedent). CPU only.
#   run_slot_redundancy.sh cells ARM          the three seed-42 cells' final epoch checkpoints -> out/<ARM>_redundancy/<group>.json
#   run_slot_redundancy.sh baseline CURRENT   CURRENT seed-42 final checkpoints                -> out/CURRENT_redundancy/<group>.json
# Each call: pins (PINS_HPL for the baseline), one slot_redundancy.py per checkpoint in parallel (written once), a line with rc, output
# path and sha256 in out/<ARM>_redundancy/runs.txt. Exit status = first non-zero rc. opt_train DB rows + held-out validation rows; no test.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageV8; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; RR=/data/yschoi/gdna_fixedh_route/steps/result
MODE=${1:-}; ARM=${2:-}
[[ "$MODE" =~ ^(cells|baseline)$ ]] && [[ "$ARM" =~ ^[A-Z][A-Z0-9]{1,11}$ ]] || { echo "usage: run_slot_redundancy.sh cells ARM | baseline CURRENT"; exit 64; }
[ "$MODE" = baseline ] && [ "$ARM" != CURRENT ] && { echo "baseline mode is for CURRENT"; exit 64; }
[ "$MODE" = cells ] && [ "$ARM" = CURRENT ] && { echo "use baseline mode for CURRENT"; exit 64; }
PIN=PINS_$ARM.txt; [ "$MODE" = baseline ] && PIN=PINS_HPL.txt
( cd $O && sha256sum -c --quiet $PIN ) || { echo "pins broken ($PIN)"; exit 3; }
OD=$O/out/${ARM}_redundancy; mkdir -p $OD
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
SFX=$ARM; [ "$MODE" = baseline ] && SFX=""
pids=(); names=(); dirs=()
for g in coco_T10W15:td1_coco_V6c1fK64apG0PSLT10W15${SFX}_N44_s42:e044 nus_base:td1_nus_V6fK64apG0PS${SFX}_N9_s42:e009 flickr25k_base:td1_flickr_V6fK64apG0PS${SFX}_N9_s42:e009; do
  IFS=: read -r grp tag ep <<< "$g"; d=$(rdir $tag) || exit 2; d=$d/epoch_ckpt/$ep
  [ -f "$d/model_state_dict.pth" ] || { echo "no checkpoint $d"; exit 2; }
  [ -e $OD/$grp.json ] && { echo "refusing: $OD/$grp.json exists (written once)"; exit 1; }
  ( timeout -k 60 5400 nice -n 10 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=4 $PY $O/slot_redundancy.py --result_dir "$d" --out $OD/$grp.json > $OD/$grp.log 2>&1 ) &
  pids+=($!); names+=($grp); dirs+=("$d")
done
frc=0
for i in "${!pids[@]}"; do
  wait ${pids[$i]}; rc=$?; o=$OD/${names[$i]}.json; sh=$( [ -f "$o" ] && sha256sum "$o" | cut -c1-16 || echo none )
  echo "$(date '+%Y-%m-%d %H:%M:%S KST') mode $MODE arm $ARM ${names[$i]} rc=$rc out $o sha $sh ckpt ${dirs[$i]}" | tee -a $OD/runs.txt
  [ $rc -ne 0 ] && [ $frc -eq 0 ] && frc=$rc
done
echo "run_slot_redundancy $MODE $ARM rc=$frc $(date '+%F %T')"; exit $frc
