#!/usr/bin/env bash
# R4-REPEAT (2026-11-03; review_macro_r4_repeat_20261103.txt section 3): the FIXED R4 (stageRK/rk_score.py --mode R4, unchanged: K8 spherical
# k-means 20 it, membership mass, CURRENT UOT + adaptive top-p, lift) on the existing seed 43 / 44 parents listed in manifest.txt, CPU only.
# Per cell: R4 mideval / decoding / near / collision (24 new scorer calls) + R0 wrapper mideval (6; must reproduce the recorded BIOG mAP / U).
# Outputs under stageRK/r4repeat/out/<mode>/<kind>/<group>_s<seed>.json; seed-42 outputs in stageRK/out are reused, never rewritten.
# Concurrency: -P 10 x OMP 4 (checked: 128 cores, load < 1). Exits with the failing status. No training, test, terminal or pin access.
#   run_r4repeat.sh all
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; K=$TD/stageRK; O=$K/r4repeat/out; M=$K/r4repeat/manifest.txt
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
par() { awk -v d=$1 -v s=$2 '$1==d && $2==s {print $3}' $M; }
score() { local m=$1 ds=$2 s=$3 k=$4 n d o W; n=$(grp $ds)_s$s; d=$(par $ds $s); [ -n "$d" ] && [ -s $d/model_state_dict.pth ] || { echo "no parent for $ds s$s"; return 1; }
  cfg $ds; o=$O/$m/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $K/rk_score.py --mode $m --"
  case $k in
    mideval) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f grp cfg par score; export PY C K O M ENVR
rc=0; J=$K/r4repeat/jobs.txt; : > $J
while read ds s d; do case $ds in \#*|"") continue;; esac; for k in mideval decoding near collision; do echo "R4 $ds $s $k" >> $J; done; echo "R0 $ds $s mideval" >> $J; done < $M
echo "jobs: $(wc -l < $J) (expected 30); start $(date '+%F %T'); load $(cut -d' ' -f1 /proc/loadavg)"
xargs -P 10 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J || rc=1
for k in mideval decoding near collision; do n=$(ls $O/R4/$k/*_s4[34].json 2>/dev/null | wc -l); echo "scored R4 $k: $n of 6"; [ $n -eq 6 ] || rc=1; done
n=$(ls $O/R0/mideval/*_s4[34].json 2>/dev/null | wc -l); echo "R0 wrapper mideval: $n of 6"; [ $n -eq 6 ] || rc=1
# controls on every R4 log: patch fired; UOT / mask / lift-order controls within the established tolerance (1e-5), finite -- not a literal "0.0"
env -u PYTHONPATH $PY - "$O" <<'PYEOF' || { echo "R4 CONTROL CHECK FAILED"; rc=1; }
import glob, json, math, re, sys
O = sys.argv[1]; bad = 0; n = 0
for f in sorted(glob.glob(f"{O}/R4/*/*_s4[34].log")):
    m = re.findall(r'^\[rk\] (\{.*\})$', open(f).read(), re.M); n += 1
    if not m: print("no [rk] line:", f); bad += 1; continue
    s = json.loads(m[-1]); ok = s.get("mode") == "R4" and s.get("patched_calls", 0) > 0
    for k in ("mask_ctrl_maxdiff_vs_current", "lift_order_maxdiff", "ctrl_maxdiff_vs_premask"):
        v = s.get(k); ok &= v is not None and math.isfinite(float(v)) and float(v) <= 1e-5
    if not ok: print("control failed:", f, {k: s.get(k) for k in ("mode", "patched_calls", "mask_ctrl_maxdiff_vs_current", "lift_order_maxdiff", "ctrl_maxdiff_vs_premask")}); bad += 1
print(f"R4 logs checked: {n}, failed: {bad}"); sys.exit(0 if bad == 0 and n == 24 else 1)
PYEOF
env -u PYTHONPATH $PY - "$O" <<'PYEOF' || { echo "R0 WRAPPER PARITY FAILED"; rc=1; }
import json, sys
O = sys.argv[1]; RA = "stageRA/postbio"; ok = True
ref = lambda g, s: (f"{RA}/mideval_lam/mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}__e044_BIOG.json" if g == "coco_T10W15" else f"{RA}/mideval/{g}_s{s}_BIOG.json")
for g in ("coco_T10W15", "nus_base", "flickr25k_base"):
    for s in (43, 44):
        a = json.load(open(f"{O}/R0/mideval/{g}_s{s}.json")); b = json.load(open(ref(g, s)))
        same = a["eval_mAP_at_R"] == b["eval_mAP_at_R"] and a["eval_unique_code_ratio"] == b["eval_unique_code_ratio"]; ok &= same
        print(f"R0 wrapper {g} s{s}: BIOG mAP@R / unique == recorded: {same}" + ("" if same else f"  ({a['eval_mAP_at_R']} vs {b['eval_mAP_at_R']}; {a['eval_unique_code_ratio']} vs {b['eval_unique_code_ratio']})"))
sys.exit(0 if ok else 1)
PYEOF
env -u PYTHONPATH $PY $K/r4repeat/summarize_r4repeat.py || rc=1
echo "run_r4repeat rc=$rc $(date '+%F %T')"; exit "$rc"
