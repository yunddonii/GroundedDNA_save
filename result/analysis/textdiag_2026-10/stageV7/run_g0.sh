#!/usr/bin/env bash
# Stage V7 step 0: g0_route.py on COCO CURRENT s42/43/44 (e044) and NUS / Flickr CURRENT s42 (final), one GPU each, 1,000 rows.
# Each job under timeout; per-job status line "rc=<n>"; the runner exits non-zero if any job failed or a JSON is missing.
set -u
cd "$(dirname "$0")" || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; RES=/home/yschoi/GroundedDNA/result; TG=../stageRA/coco_targets_v6c1f.npz
TO=5400; KA=60
job() {  # name gpu run ckpt targets
  local n=$1 g=$2 r=$3 c=$4 t=$5 s0 rc
  s0=$(date +%s)
  if [ -n "$t" ]; then
    CUDA_VISIBLE_DEVICES=$g timeout -k $KA $TO $PY g0_route.py --run "$r" --ckpt "$c" --targets "$t" --n 1000 --out out/g0_$n.json > out/g0_$n.log 2>&1; rc=$?
  else
    CUDA_VISIBLE_DEVICES=$g timeout -k $KA $TO $PY g0_route.py --run "$r" --ckpt "$c" --n 1000 --out out/g0_$n.json > out/g0_$n.log 2>&1; rc=$?
  fi
  echo "rc=$rc seconds=$(( $(date +%s) - s0 ))" > out/g0_$n.status
}
C=V6c1fK64apG0PSLT10W15_N44
job coco_s42 0 "$RES/261031+mscoco_setting1_td1_coco_${C}_s42+bs+64+e+60+proj_lr+0.001" epoch_ckpt/e044/model_state_dict.pth $TG &
job coco_s43 1 "$RES/261031+mscoco_setting1_td1_coco_${C}_s43+bs+64+e+60+proj_lr+0.001" epoch_ckpt/e044/model_state_dict.pth $TG &
job coco_s44 2 "$RES/261031+mscoco_setting1_td1_coco_${C}_s44+bs+64+e+60+proj_lr+0.001" epoch_ckpt/e044/model_state_dict.pth $TG &
job nus_s42 3 "$RES/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001" model_state_dict.pth "" &
job flickr_s42 4 "$RES/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001" model_state_dict.pth "" &
wait
bad=0
for n in coco_s42 coco_s43 coco_s44 nus_s42 flickr_s42; do
  st=$(cat out/g0_$n.status 2>/dev/null || echo "rc=missing")
  echo "$n $st json=$([ -s out/g0_$n.json ] && echo present || echo absent)"
  case "$st" in rc=0\ *) [ -s out/g0_$n.json ] || bad=1;; *) bad=1;; esac
done
echo "jobs 5, failed flag $bad"
exit $bad
