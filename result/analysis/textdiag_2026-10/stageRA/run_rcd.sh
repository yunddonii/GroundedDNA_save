#!/usr/bin/env bash
# Addendum RCD (2026-11-01): one-step deployment-path recentring, full same-BIOG evaluation on the 9 v6 base finals + COCO T10W15 x 3.
# Builds 12 RC-D fits + 3 identity fits (s42 base per dataset, positive control: must reproduce the existing BIOG val mAP@R exactly); scores RC-D with
# offline_mideval and codon_word_decoding (under postbio BIOG), codon_distance_sharing (global_stratified + near-codon, own projection) and
# collision_decomp; computes the missing COCO T10W15 CURRENT near-codon outputs; CPU; "N of N"; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/rcd; mkdir -p $O/out
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
build() { local n=$1 d=$2 id=$3; [ -s $O/$n.pt ] && return 0
  timeout 3600 env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/rcd.py build --result_dir $d --out $O/$n.pt $id > $O/build_$n.log 2>&1; }
one() { local n=$1 d=$2 k=$3 fit=$4 ds o; ds=${n%%_*}; cfg $ds; o=$O/out/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  local W="$PY stageRA/rcd.py score --fit $O/$fit.pt --"
  case $k in
    mideval|control) timeout 7200 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    curnear) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f cfg build one; export PY C ENVR O
rc=0
: > $O/builds.txt; cp stageRA/collision/jobs.txt $O/runs.txt
while read -r n d; do echo "$n $d" >> $O/builds.txt; done < $O/runs.txt
grep "_base_s42 " $O/runs.txt | while read -r n d; do echo "id_$n $d --identity" >> $O/builds.txt; done
xargs -P 6 -L 1 bash -c 'build "$0" "$1" "${2:-}"' < $O/builds.txt || rc=1
nf=$(ls $O/*.pt 2>/dev/null | wc -l); echo "fits: $nf of 15"; [ "$nf" -eq 15 ] || rc=1
: > $O/jobs.txt
while read -r n d; do for k in mideval decoding near collision; do echo "$n $d $k $n" >> $O/jobs.txt; done; done < $O/runs.txt
grep "_base_s42 " $O/runs.txt | while read -r n d; do echo "$n $d control id_$n" >> $O/jobs.txt; done
grep "^coco_T10W15" $O/runs.txt | while read -r n d; do echo "$n $d curnear none" >> $O/jobs.txt; done
echo "jobs: $(wc -l < $O/jobs.txt) (expected 54)"
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2" "$3"' < $O/jobs.txt || rc=1
for k in mideval decoding near collision; do n=$(ls $O/out/$k/*_s4[234].json 2>/dev/null | wc -l); echo "scored $k: $n of 12"; [ "$n" -eq 12 ] || rc=1; done
nc=$(ls $O/out/curnear/*_s4[234].json 2>/dev/null | wc -l); echo "CURRENT near T10W15: $nc of 3"; [ "$nc" -eq 3 ] || rc=1
f=$(grep -L "patched quantizer calls [1-9]" $O/out/{mideval,decoding,near,collision,control}/*.log 2>/dev/null | wc -l); echo "logs where the patch never applied: $f"; [ "$f" -eq 0 ] || rc=1
env -u PYTHONPATH $PY - <<'PYEOF' || { echo "CONTROL FAILED"; rc=1; }
import json, sys
ok = True
for ds in ("coco", "nus", "flickr25k"):
    a = json.load(open(f"stageRA/postbio/mideval/{ds}_base_s42_BIOG.json")); c = json.load(open(f"stageRA/rcd/out/control/{ds}_base_s42.json"))
    same = a["eval_mAP_at_R"] == c["eval_mAP_at_R"] and a["eval_unique_code_ratio"] == c["eval_unique_code_ratio"]; ok &= same
    print(f"control {ds} s42: identity-centre patch == existing base BIOG (mAP@R, unique): {same}")
sys.exit(0 if ok else 1)
PYEOF
echo "run_rcd rc=$rc $(date '+%F %T')"; exit "$rc"
