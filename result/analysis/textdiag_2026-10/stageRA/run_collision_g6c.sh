#!/usr/bin/env bash
# Collision decomposition of the completed G6c fits (post-processing; no new fit): collision_decomp.py under g6c_hq.py score --fit (patched quantizer).
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/collision
: > $O/jobs_g6c.txt; while read -r ds s d; do for v in hq hq0; do echo "$ds $s $d $v" >> $O/jobs_g6c.txt; done; done < stageRA/codonmap/runs.txt
one() { local ds=$1 s=$2 d=$3 v=$4 n=$1_$4_s$2; [ -s $O/$n.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/g6c_hq.py score --fit stageRA/g6c/${v}_${ds}_base_s$s.pt -- \
    stageRA/collision_decomp.py --result_dir $d --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O
xargs -P 6 -L 1 bash -c 'one "$0" "$1" "$2" "$3"' < $O/jobs_g6c.txt; rc=$?
n=$(ls $O/*_hq_s4[234].json $O/*_hq0_s4[234].json 2>/dev/null | wc -l); f=$(grep -L "patched quantizer calls [1-9]" $O/*_hq*_s4[234].log 2>/dev/null | wc -l)
echo "decomposed $n of 18; logs where the patch never applied: $f"; [ "$n" -eq 18 ] && [ "$f" -eq 0 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || rc=1
import json, glob, sys
ok = True
for f in sorted(glob.glob("stageRA/collision/*_hq*_s4[234].json")):
    c = json.load(open(f)); n = f.split("/")[-1][:-5]; ds, v, s = n.split("_")[0], n.split("_")[1], n.split("_s")[-1]
    m = json.load(open(f"stageRA/g6c/out/{v}/mideval/{ds}_base_s{s}.json")); same = abs(c["BIOG"]["U_over_N"] - m["eval_unique_code_ratio"]) < 1e-12
    ok &= same; print(f"control {n}: U_B/N == G6c BIOG unique: {same}")
sys.exit(0 if ok else 1)
PYEOF
echo "collision_g6c rc=$rc $(date '+%F %T')"; exit "$rc"
