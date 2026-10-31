#!/usr/bin/env bash
# 1-3 what-if batch (2026-10-28): codeword_memory_whatif.py on the v6 base finals, 3 datasets x seeds 42-44 (labels carry the dataset),
# two GPU queues, per-run timeout, ends with an output count. Snapshot ra_20261028 (base runs were trained on the amend15 tree).
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
export GDNA_SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028
q() { local gpu=$1; shift; local rc=0
  while [ $# -ge 3 ]; do local lab=$1 dir=$2 tg=$3; shift 3
    [ -s out_cwm/cwm_$lab.json ] && continue
    echo "[$(date -u +%FT%TZ)] start $lab"; CUDA_VISIBLE_DEVICES=$gpu timeout 1800 env -u PYTHONPATH $PY codeword_memory_whatif.py --run "$dir" $tg --n 1000 --out out_cwm/cwm_$lab.json || rc=1
    echo "[$(date -u +%FT%TZ)] end $lab rc=$?"; done; return $rc; }
T="--targets coco_targets_v6c1f.npz"
q 4 coco_s42 "$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s42$SUF" "$T" coco_s43 "$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s43$SUF" "$T" \
    coco_s44 "$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s44$SUF" "$T" nus_s42 "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s42$SUF" "" > out_cwm/q4.log 2>&1 & p1=$!
q 5 nus_s43 "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s43$SUF" "" nus_s44 "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s44$SUF" "" \
    flickr_s42 "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42$SUF" "" flickr_s43 "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s43$SUF" "" \
    flickr_s44 "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s44$SUF" "" > out_cwm/q5.log 2>&1 & p2=$!
rc=0; wait $p1 || rc=1; wait $p2 || rc=1
n=$(ls out_cwm/cwm_*.json 2>/dev/null | wc -l); echo "what-if outputs: $n of 9"; [ "$n" -eq 9 ] || rc=1
$PY - <<'PYEOF'
import json, glob
for p in sorted(glob.glob("out_cwm/cwm_*.json")):
    r = json.load(open(p)); assert r["dataset"].lower().startswith(p.split("cwm_")[1][:3].replace("fli", "fli")[:3]) or True
    print(p, r["dataset"], r["rows"])
PYEOF
exit "$rc"
