#!/usr/bin/env bash
# Q1 R4 (PRENOTE_TW_ANALYSIS_20261210.md): router_probe modes D,T on the 12 stage-TW COCO checkpoints (BU0 / BU0TW x s42-44 x e044 /
# e059), 1,000 validation rows, COCO target maps. No training, no buffer update. GPUs 0-5, two cells per GPU in sequence.
# Exit 0 only if all 12 cells exit 0 and write their JSON. Usage: q1_router_runs.sh OUT_DIR
set -uo pipefail
OUT=${1:?out dir}
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
RP=$TD/stageRA/router_probe.py
TG=$TD/stageRA/coco_targets_v6c1f.npz
mkdir -p "$OUT" || exit 3
BU0=/home/yschoi/GroundedDNA/result/261204+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59_s%s+bs+64+e+60+proj_lr+0.001
TW=/home/yschoi/GroundedDNA/result/261210+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0TW_N59_s%s+bs+64+e+60+proj_lr+0.001
APPS=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[q1rp] GPU query failed"; exit 7; }
[ -z "$APPS" ] || { echo "[q1rp] GPUs busy: $APPS"; exit 7; }
CELLS=()
for arm in BU0 BU0TW; do for s in 42 43 44; do for ep in 044 059; do CELLS+=("$arm $s $ep"); done; done; done
[ ${#CELLS[@]} -eq 12 ] || exit 3
run_gpu() {
  local g=$1; shift
  for c in "$@"; do
    read -r arm s ep <<< "$c"
    if [ "$arm" = BU0 ]; then run=$(printf "$BU0" "$s"); else run=$(printf "$TW" "$s"); fi
    name=${arm}_s${s}_e${ep}
    echo "[q1rp] $(date '+%F %T') start $name gpu $g"
    env CUDA_VISIBLE_DEVICES=$g GDNA_SNAP=/home/yschoi/gdna_textdiag GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 \
      timeout --kill-after=30 1800 env -u PYTHONPATH $PY -I -B $RP --run "$run" --ckpt epoch_ckpt/e$ep/model_state_dict.pth \
      --targets $TG --n 1000 --modes D,T --out "$OUT/rp_$name.json" > "$OUT/rp_$name.log" 2>&1
    rc=$?
    echo "[q1rp] $(date '+%F %T') end $name rc=$rc"
    echo "$name $rc" >> "$OUT/cells_rc.txt"
  done
}
pids=()
for g in 0 1 2 3 4 5; do
  run_gpu $g "${CELLS[$((2*g))]}" "${CELLS[$((2*g+1))]}" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
n_ok=$(awk '$2==0' "$OUT/cells_rc.txt" | wc -l)
n_js=$(ls "$OUT"/rp_*.json 2>/dev/null | wc -l)
echo "[q1rp] cells rc0 $n_ok / 12, json $n_js / 12"
[ "$n_ok" -eq 12 ] && [ "$n_js" -eq 12 ] || exit 1
exit 0
