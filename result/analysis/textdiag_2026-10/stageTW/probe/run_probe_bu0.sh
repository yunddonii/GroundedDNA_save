#!/usr/bin/env bash
# Stage TW: confidence-allocation probe on the 18 CURRENT-BU0 endpoint checkpoints (3 datasets x seeds 42/43/44 x P/L), validation rows,
# routes D and T, what-if windows. One GPU per dataset queue; a queue stops at its first failure; no retry. Read-only on the runs.
set -uo pipefail
P=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/probe
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
W=.6/.95,.5/.9,.4/.8,.3/.7,.2/.6
R=/home/yschoi/GroundedDNA/result
export GDNA_NUM_SEMANTIC_PARTS=5
q() {  # gpu ds tag P_epoch rundir_prefix
  local g=$1 ds=$2 pfx=$3 pe=$4
  for s in 42 43 44; do
    local run; run=$(ls -d "$R"/*"${pfx}_s${s}+bs+64+e+60+proj_lr+0.001")
    for ep in $pe 059; do
      CUDA_VISIBLE_DEVICES=$g timeout 1800 $PY -B $P/conf_alloc.py --run "$run" --ckpt epoch_ckpt/e${ep}/model_state_dict.pth \
        --modes D,T --windows $W --out $P/out_bu0/BU0_${ds}_s${s}_e${ep}.json > $P/out_bu0/BU0_${ds}_s${s}_e${ep}.log 2>&1 || { echo "FAIL $ds s$s e$ep"; return 1; }
      echo "ok $ds s$s e$ep $(date '+%T')"
    done
  done
}
q 0 coco  mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59 044 & a=$!
q 1 nus   nuswide_setting1_td1_nus_V6fK64apG0PSBU0_N59 009 & b=$!
q 2 flickr flickr25k_setting1_td1_flickr_V6fK64apG0PSBU0_N59 009 & c=$!
rc=0; for p in $a $b $c; do wait $p || rc=1; done
n=$(ls $P/out_bu0/*.json | wc -l); echo "json files: $n of 18"; [ "$n" = 18 ] || rc=1
exit $rc
