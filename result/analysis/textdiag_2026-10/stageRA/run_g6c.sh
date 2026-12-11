#!/usr/bin/env bash
# Addendum G6c (2026-11-01): fit the HQ r1.1 metric (alpha 1 = hq, alpha 0 = hq0) on the 9 v6 base finals (opt_train only), score both with the model's
# own codon heads + global-first projection (offline_mideval with codewords-per-codon, codon_word_decoding, global_stratified); CURRENT control on seed 42
# of each dataset must reproduce the existing base BIOG val mAP@R exactly; CPU; "N of N"; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/g6c; mkdir -p $O
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
build() { local ds=$1 s=$2 d=$3 v=$4 al; cfg $ds; [ $v = hq ] && al=1 || al=0; [ -s $O/${v}_${ds}_base_s$s.pt ] && return 0
  timeout 3600 env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/g6c_hq.py build --alpha $al --result_dir $d \
    --caption_file $REF/$CAPF --slot2_field $FIELD --out $O/${v}_${ds}_base_s$s.pt > $O/build_${v}_${ds}_s$s.log 2>&1; }
one() { local ds=$1 s=$2 d=$3 v=$4 k=$5 o n W; cfg $ds; o=$O/out/$v/$k; mkdir -p $o; n=${ds}_base_s$s; [ -s $o/$n.json ] && return 0
  if [ $v = current ]; then W="$PY stageRA/g6c_hq.py score --current --merge_out $o/$n.merge.json -- stageRA/postbio_score.py --mode BIOG --"
  else W="$PY stageRA/g6c_hq.py score --fit $O/${v}_$n.pt --merge_out $o/$n.merge.json -- stageRA/postbio_score.py --mode BIOG --"; fi
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    gstrat) timeout 3600 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f cfg build one; export PY C ENVR O
rc=0
: > $O/builds.txt; while read -r ds s d; do for v in hq hq0; do echo "$ds $s $d $v" >> $O/builds.txt; done; done < stageRA/codonmap/runs.txt
xargs -P 6 -L 1 bash -c 'build "$0" "$1" "$2" "$3"' < $O/builds.txt || rc=1
nf=$(ls $O/hq_*_base_s4[234].pt $O/hq0_*_base_s4[234].pt 2>/dev/null | wc -l); echo "fits: $nf of 18"; [ "$nf" -eq 18 ] || rc=1
: > $O/jobs.txt; while read -r ds s d; do [ "$s" = 42 ] && echo "$ds $s $d current mideval" >> $O/jobs.txt
  for v in hq hq0; do for k in mideval decoding gstrat; do echo "$ds $s $d $v $k" >> $O/jobs.txt; done; done; done < stageRA/codonmap/runs.txt
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2" "$3" "$4"' < $O/jobs.txt || rc=1
n=$(ls $O/out/hq*/*/*_base_s4[234].json 2>/dev/null | wc -l); f=$(grep -L "patched quantizer calls [1-9]" $O/out/hq*/*/*.log 2>/dev/null | wc -l)
echo "scored $n of 54; HQ logs where the patch never applied: $f"; [ "$n" -eq 54 ] && [ "$f" -eq 0 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || { echo "CONTROL FAILED"; rc=1; }
import json, sys
ok = True
for ds in ("coco", "nus", "flickr25k"):
    a = json.load(open(f"stageRA/postbio/mideval/{ds}_base_s42_BIOG.json")); c = json.load(open(f"stageRA/g6c/out/current/mideval/{ds}_base_s42.json"))
    same = a["eval_mAP_at_R"] == c["eval_mAP_at_R"] and a["eval_unique_code_ratio"] == c["eval_unique_code_ratio"]; ok &= same
    print(f"control {ds} s42: CURRENT through the G6c wrapper == existing base BIOG (mAP@R, unique): {same}")
sys.exit(0 if ok else 1)
PYEOF
echo "run_g6c rc=$rc $(date '+%F %T')"; exit "$rc"
