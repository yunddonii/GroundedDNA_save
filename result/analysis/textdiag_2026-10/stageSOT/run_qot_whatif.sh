#!/usr/bin/env bash
# Stage SOT step 3 batch (2026-10-28): qot_whatif.py on the v6 base finals (COCO N44, NUS / Flickr N9; seeds 42-44; labels carry the
# dataset), gamma 10, 20, 40, 1000 held-out rows (Flickr 500); free GPUs only (PDT cells hold others), per-run timeout, output count.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSOT || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
export GDNA_SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028c
mapfile -t G < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#G[@]} -ge 1 ] || { echo "no free GPU"; exit 1; }; echo "free GPUs: ${G[*]}"
T="--targets ../stageRA/coco_targets_v6c1f.npz"
jobs=()
for s in 42 43 44; do
  jobs+=("coco_s$s|$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s$s$SUF|$T")
  jobs+=("nus_s$s|$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s$s$SUF|")
  jobs+=("flickr_s$s|$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s$s$SUF|")
done
q() { local gpu=$1; shift; local rc=0
  for j in "$@"; do IFS='|' read -r lab run tg <<< "$j"; [ -s out/qot_$lab.json ] && continue
    CUDA_VISIBLE_DEVICES=$gpu timeout 2400 env -u PYTHONPATH $PY qot_whatif.py --run "$run" $tg --n 1000 --gammas 10,20,40 --out out/qot_$lab.json > out/qot_$lab.log 2>&1 || rc=1
    echo "[$(date -u +%FT%TZ)] $lab rc=$?"; done; return $rc; }
NQ=${#G[@]}; [ $NQ -gt 3 ] && NQ=3; pids=()
for i in $(seq 0 $((NQ - 1))); do part=(); for k in $(seq $i $NQ $((${#jobs[@]} - 1))); do part+=("${jobs[$k]}"); done; q ${G[$i]} "${part[@]}" & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
n=$(ls out/qot_{coco,nus,flickr}_s4[234].json 2>/dev/null | wc -l); echo "what-if outputs: $n of 9"; [ "$n" -eq 9 ] || rc=1
exit $rc
