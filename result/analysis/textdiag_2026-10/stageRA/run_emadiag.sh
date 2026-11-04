#!/usr/bin/env bash
# EMA codebook diagnosis (2026-11-01): ema_diag.py under postbio BIOG on the 9 v6 base finals; control CURRENT DB_all == existing BIOG mAP@R; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/emadiag; mkdir -p $O
one() { local ds=$1 s=$2 d=$3 n=$1_base_s$2; [ -s $O/$n.json ] && return 0
  timeout 5400 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stageRA/ema_diag.py --result_dir $d --out $O/$n.json > $O/$n.log 2>&1; }
export -f one; export PY O
xargs -P 5 -L 1 bash -c 'one "$0" "$1" "$2"' < stageRA/codonmap/runs.txt; rc=$?
n=$(ls $O/*_base_s4[234].json 2>/dev/null | wc -l); echo "diagnosed $n of 9"; [ "$n" -eq 9 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || { echo "CONTROL FAILED"; rc=1; }
import json, glob, sys
ok = True
for f in sorted(glob.glob("stageRA/emadiag/*_base_s4[234].json")):
    o = json.load(open(f)); n = f.split("/")[-1][:-5]; m = json.load(open(f"stageRA/postbio/mideval/{n}_BIOG.json"))
    same = o["retrieval_BIOG_mAP_at_R"]["CURRENT"]["DB_all"] == m["eval_mAP_at_R"]; ok &= same and o["routing_modes"]["D"] != "text" and o["routing_modes"]["Ta"] == "text"
    print(f"control {n}: CURRENT DB_all == BIOG offline_mideval: {same}; routing modes {o['routing_modes']}")
sys.exit(0 if ok else 1)
PYEOF
echo "emadiag rc=$rc $(date '+%F %T')"; exit "$rc"
