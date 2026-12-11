#!/usr/bin/env bash
# (2026-11-19, stage V8 R6; supervision audit_R6_code_launch item 3) explicit null-statistics runs, separate from run_step.sh's five scorers.
#   run_null_stats.sh smoke ARM GPU      the ARM Flickr smoke checkpoint (run root)              -> out/<ARM>_nullstats/smoke.json
#   run_null_stats.sh cells ARM GPU      the three seed-42 cells' final epoch checkpoints        -> out/<ARM>_nullstats/<group>.json
#   run_null_stats.sh baseline CURRENT GPU   CURRENT seed-42 final checkpoints (--baseline mode)  -> out/CURRENT_nullstats/<group>.json
# Each call: pins (PINS_NUL for baseline), one null_stats.py per checkpoint (written once; exit 2 = INVALID), a summary line with rc,
# output path and sha256 in out/<ARM>_nullstats/runs.txt. Exit status = first non-zero rc. Validation rows only; no test split.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageV8; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; RR=/data/yschoi/gdna_fixedh_route/steps/result
MODE=${1:-}; ARM=${2:-}; GPU=${3:-}
[[ "$MODE" =~ ^(smoke|cells|baseline)$ ]] && [[ "$ARM" =~ ^[A-Z][A-Z0-9]{1,11}$ ]] && [[ "$GPU" =~ ^[0-9]$ ]] || { echo "usage: run_null_stats.sh smoke|cells|baseline ARM GPU"; exit 64; }
[ "$MODE" = baseline ] && [ "$ARM" != CURRENT ] && { echo "baseline mode is for CURRENT"; exit 64; }
PIN=PINS_$ARM.txt; [ "$MODE" = baseline ] && PIN=PINS_NUL.txt
( cd $O && sha256sum -c --quiet $PIN ) || { echo "pins broken ($PIN)"; exit 3; }
OD=$O/out/${ARM}_nullstats; mkdir -p $OD
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
SFX=$ARM; [ "$MODE" = baseline ] && SFX=""
jobs=()
if [ "$MODE" = smoke ]; then
  T=$(cd $O && $PY -c "import sys, gen_step as G; print(G.smoke_tag(sys.argv[1]))" $ARM) || exit 2
  d=$(rdir $T) || exit 2; jobs+=("smoke|$d")
else
  for g in coco_T10W15:td1_coco_V6c1fK64apG0PSLT10W15${SFX}_N44_s42:e044 nus_base:td1_nus_V6fK64apG0PS${SFX}_N9_s42:e009 flickr25k_base:td1_flickr_V6fK64apG0PS${SFX}_N9_s42:e009; do
    IFS=: read -r grp tag ep <<< "$g"; d=$(rdir $tag) || exit 2; jobs+=("$grp|$d/epoch_ckpt/$ep")
  done
fi
frc=0
for j in "${jobs[@]}"; do
  n=${j%%|*}; d=${j#*|}; o=$OD/$n.json
  BL=""; [ "$MODE" = baseline ] && BL="--baseline"
  timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$GPU GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=4 $PY $O/null_stats.py $BL --result_dir "$d" --out "$o" > $OD/$n.log 2>&1
  rc=$?; sh=$( [ -f "$o" ] && sha256sum "$o" | cut -c1-16 || echo none )
  echo "$(date '+%Y-%m-%d %H:%M:%S KST') mode $MODE arm $ARM $n rc=$rc out $o sha $sh ckpt $d" | tee -a $OD/runs.txt
  [ $rc -ne 0 ] && [ $frc -eq 0 ] && frc=$rc
done
exit $frc
