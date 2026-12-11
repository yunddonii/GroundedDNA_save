#!/usr/bin/env bash
# Stage TW final confidence-allocation probe (PREREGISTRATION_TW.md layer 2). Frozen probe probe/conf_alloc.py on BU0 and BU0TW:
# 3 datasets x seeds 42/43/44 x P/L (COCO e044 / NUS e009 / Flickr e009; L = e059) = 36 checkpoints, routes D and T, ALL validation
# rows (--n 0), NO what-if windows. Read-only on the runs; no training, no buffer update kept.
#   run_probe_tw.sh "G0 G1 G2"   one GPU per dataset queue (COCO, NUS, Flickr); each queue runs BU0 then BU0TW, seed 42..44, P then L;
#                                a queue stops at its own first failure; nothing is retried. 1800 s per checkpoint (kill-after 30).
# Preflight: out_final absent; PINS_TW verified; out/cells/CELLS_OK.json pass with the same PIN sha; GPUs valid / distinct / idle;
# every run dir found exactly once. Afterwards: 36 JSON files, PIN re-verified, then probe_table.py once.
# rc: 2 usage, 3 pins, 4 output exists, 7 GPU busy / query failed, 8 cells evidence missing, 9 run dir not unique,
#     10 a probe failed, 11 output count wrong, 12 pins changed, 19 table failed
set -uo pipefail
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW
P=$L/probe; OUT=$P/out_final
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; SUF=+bs+64+e+60+proj_lr+0.001
PINS=$L/PINS_TW.txt
FC=td1_coco_V6c1fK64apG0PSLT10W15; FN=td1_nus_V6fK64apG0PS; FF=td1_flickr_V6fK64apG0PS
[ $# -eq 1 ] || { echo "usage: run_probe_tw.sh \"G0 G1 G2\""; exit 2; }
read -ra G <<< "$1"; [ ${#G[@]} -eq 3 ] || { echo "give exactly 3 GPUs"; exit 2; }
[ ! -e $OUT ] || { echo "[twp] $OUT exists; runs once"; exit 4; }
pins() { ( cd / && timeout --kill-after=30 1800 sha256sum --check --strict --quiet $PINS ) || { echo "[twp] pins broken"; return 1; }; }
PIN_SHA=$(sha256sum $PINS | cut -c1-64) || exit 3
pins || exit 3
timeout 120 $PY -I -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['pass'] is True and d['pins_sha256'] == sys.argv[2]" \
  $L/out/cells/CELLS_OK.json "$PIN_SHA" || { echo "[twp] no passing out/cells/CELLS_OK.json for this PIN file"; exit 8; }
VALID=$(timeout 60 nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[twp] GPU index query failed"; exit 7; }
APPS=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[twp] GPU query failed"; exit 7; }
declare -A SEEN
for g in "${G[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[twp] not a GPU index: $g"; exit 2; }
  [ -z "${SEEN[$g]:-}" ] || { echo "[twp] GPU $g given twice"; exit 2; }; SEEN[$g]=1
  u=$(timeout 60 nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[twp] GPU $g query failed"; exit 7; }
  echo "$APPS" | grep -q "$u" && { echo "[twp] GPU $g busy"; exit 7; }
done
onedir() { local m; mapfile -t m < <(ls -d $R/*_$1$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[twp] run dir for $1: ${#m[@]}" >&2; return 1; }; echo "${m[0]}"; }
for arm in BU0 BU0TW; do for f in $FC $FN $FF; do for s in 42 43 44; do onedir ${f}${arm}_N59_s$s > /dev/null || exit 9; done; done; done
mkdir $OUT || exit 4
cp $PINS $OUT/PINS_at_start.txt
echo "[twp] start $(date '+%F %T %Z') GPUs ${G[*]}"
export GDNA_NUM_SEMANTIC_PARTS=5
q() {  # gpu ds family P_epoch
  local g=$1 ds=$2 fam=$3 pe=$4 arm s ep run o rc
  for arm in BU0 BU0TW; do for s in 42 43 44; do
    run=$(onedir ${fam}${arm}_N59_s$s) || return 1
    for ep in $pe 059; do
      o=$OUT/${arm}_${ds}_s${s}_e${ep}
      CUDA_VISIBLE_DEVICES=$g timeout --kill-after=30 1800 env -u PYTHONPATH $PY -I -B $P/conf_alloc.py --run "$run" \
        --ckpt epoch_ckpt/e${ep}/model_state_dict.pth --modes D,T --n 0 --out $o.json > $o.log 2>&1; rc=$?
      echo "$rc|${arm}_${ds}_s${s}_e${ep}|$(date '+%F %T')" >> $OUT/probes.txt
      [ $rc -eq 0 ] || { echo "[twp] FAIL ${arm} $ds s$s e$ep rc $rc"; return 1; }
    done
  done; done
}
q ${G[0]} coco $FC 044 & a=$!
q ${G[1]} nus $FN 009 & b=$!
q ${G[2]} flickr $FF 009 & c=$!
crc=0; for p in $a $b $c; do wait $p || crc=1; done
n=$(ls $OUT/*.json 2>/dev/null | wc -l); n0=$(grep -c '^0|' $OUT/probes.txt)
echo "[twp] end $(date '+%F %T %Z'): json $n of 36, rc-0 probes $n0"
[ $crc -eq 0 ] || exit 10
[ "$n" -eq 36 ] && [ "$n0" -eq 36 ] || exit 11
[ "$(sha256sum $PINS | cut -c1-64)" = "$PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[twp] PIN file changed"; exit 12; }
pins || exit 12
timeout --kill-after=30 600 $PY -I -B $P/probe_table.py --in_dir $OUT --cells_check $L/out/cells/cells_check.json --out_dir $L/out/probe_table \
  > $OUT/table.log 2>&1 || { echo "[twp] probe_table failed (see $OUT/table.log)"; exit 19; }
echo "[twp] table written $(date '+%F %T %Z'): $L/out/probe_table/PROBE_TW.md"
