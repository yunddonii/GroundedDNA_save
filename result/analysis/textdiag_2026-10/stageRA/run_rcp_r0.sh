#!/usr/bin/env bash
# Addendum RCP-R0 (2026-11-02): rcp.py under postbio BIOG, CPU only.
#   run_rcp_r0.sh precheck : selftest + identity control on one working parent per dataset (s42): identity codes == CURRENT, collapsed-centre
#                            negative changes the codes, CURRENT DB_all == the existing BIOG offline_mideval value, routing modes, patch calls > 0.
#   run_rcp_r0.sh r0       : the 9 working parents (COCO T10W15 N44 e044, NUS / Flickr base N9 e009, s42-44) -> "N of N" -> summarize_rcp_r0.py.
# Exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; O=stageRA/rcp; mkdir -p $O/out $O/id
R=/home/yschoi/GroundedDNA/result
par() { case $1 in
  coco) echo "$R/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044";;
  nus) echo "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";;
  flickr25k) echo "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";; esac; }
one() { local ds=$1 s=$2 dir=$3 flag=${4:-} n o; n=${ds}_s$s; o=$O/out; [ -n "$flag" ] && o=$O/id; [ -s $o/$n.json ] && return 0
  timeout 5400 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stageRA/rcp.py --result_dir "$(par $ds $s)" --out $o/$n.json $flag > $o/$n.log 2>&1; }
export -f one par; export PY O R
rc=0
case ${1:-} in
precheck)
  env -u PYTHONPATH $PY stageRA/rcp.py selftest || rc=1
  printf "coco 42 x --identity\nnus 42 x --identity\nflickr25k 42 x --identity\n" | xargs -P 3 -L 1 bash -c 'one "$0" "$1" "$2" "$3"' || rc=1
  n=$(ls $O/id/*_s42.json 2>/dev/null | wc -l); echo "identity controls: $n of 3"; [ "$n" -eq 3 ] || rc=1
  env -u PYTHONPATH $PY - <<'PYEOF' || { echo "IDENTITY CONTROL FAILED"; rc=1; }
import json, sys
ref = {"coco": "stageRA/postbio/mideval_lam/mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42__e044_BIOG.json",
       "nus": "stageRA/postbio/mideval/nus_base_s42_BIOG.json", "flickr25k": "stageRA/postbio/mideval/flickr25k_base_s42_BIOG.json"}
ok = True
for ds, p in ref.items():
    o = json.load(open(f"stageRA/rcp/id/{ds}_s42.json")); m = json.load(open(p))["eval_mAP_at_R"]
    c = [o["identity_exact"], o["negative_changes_codes"], o["retrieval_BIOG"]["CURRENT"]["mAP_DB_all"] == m,
         o["routing_modes"]["Tp"] == ["text"] and "text" not in o["routing_modes"]["D"], o["patched_quantizer_calls"] > 0]
    ok &= all(c); print(f"{ds}: identity exact {c[0]}, negative changes codes {c[1]}, CURRENT DB_all == BIOG offline_mideval {c[2]} "
                        f"({o['retrieval_BIOG']['CURRENT']['mAP_DB_all']!r} vs {m!r}), routing {c[3]}, patch calls {o['patched_quantizer_calls']}")
sys.exit(0 if ok else 1)
PYEOF
  ;;
r0)
  for ds in coco nus flickr25k; do for s in 42 43 44; do echo "$ds $s x"; done; done | xargs -P 5 -L 1 bash -c 'one "$0" "$1" "$2"' || rc=1
  n=$(ls $O/out/*_s4[234].json 2>/dev/null | wc -l); echo "R0 outputs: $n of 9"; [ "$n" -eq 9 ] || rc=1
  f=$(grep -L "patched quantizer\|\[rcp\]" $O/out/*.log 2>/dev/null | wc -l); echo "logs without an [rcp] line: $f"; [ "$f" -eq 0 ] || rc=1
  env -u PYTHONPATH $PY stageRA/summarize_rcp_r0.py || rc=1
  ;;
*) echo "usage: run_rcp_r0.sh precheck|r0"; exit 2;;
esac
echo "rcp_$1 rc=$rc $(date '+%F %T')"; exit "$rc"
