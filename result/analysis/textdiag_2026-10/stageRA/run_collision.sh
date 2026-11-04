#!/usr/bin/env bash
# Collision decomposition (2026-11-01): the 9 v6 base finals + COCO T10W15 x 3 (validation DB, image-only); control U_B/N == existing BIOG unique; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/collision; mkdir -p $O
: > $O/jobs.txt
while read -r ds s d; do echo "${ds}_base_s$s $d" >> $O/jobs.txt; done < stageRA/codonmap/runs.txt
grep -E "^coco .*LT10W15_N44" stageV6/vlam_lists/finals.txt | while read -r ds d; do s=$(echo $d | sed -E 's/.*_s(4[234])\+.*/\1/'); echo "coco_T10W15_s$s $d" >> $O/jobs.txt; done
one() { local n=$1 d=$2; [ -s $O/$n.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/collision_decomp.py --result_dir $d --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O
xargs -P 6 -L 1 bash -c 'one "$0" "$1"' < $O/jobs.txt; rc=$?
n=$(ls $O/*_s4[234].json 2>/dev/null | wc -l); echo "decomposed $n of 12"; [ "$n" -eq 12 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || { echo "CONTROL FAILED"; rc=1; }
import json, os, sys
ok = True
for f in sorted(os.listdir("stageRA/collision")):
    if not f.endswith(".json") or "_s4" not in f:
        continue
    c = json.load(open("stageRA/collision/" + f)); n = f[:-5]; ds, kind, s = n.split("_")[0], n.split("_")[1], n.split("_s")[-1]
    p = f"stageRA/postbio/mideval/{ds}_base_s{s}_BIOG.json" if kind == "base" else f"stageRA/postbio/mideval_lam/mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}__e044_BIOG.json"
    m = json.load(open(p)); same = c["BIOG"]["U_over_N"] == m["eval_unique_code_ratio"] and c["N"] == m["n_db"]; ok &= same and c["monotone_UK_UR_UB"]
    print(f"control {n}: U_B/N == BIOG offline_mideval unique and N: {same}; U_K >= U_R >= U_B: {c['monotone_UK_UR_UB']}")
sys.exit(0 if ok else 1)
PYEOF
echo "collision rc=$rc $(date '+%F %T')"; exit "$rc"
