#!/usr/bin/env bash
# Addendum GATE G6: fit the word-score re-quantiser on the 9 v6 base finals (opt_train only), then score MAJ / BIJ with offline_mideval,
# codon_word_decoding and global_stratified on the global-first DNA; CPU; "N of N".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/requant
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
build() { local ds=$1 s=$2 d=$3; cfg $ds; [ -s stageRA/requant/${ds}_base_s$s.pkl ] && return 0
  timeout 3600 env -u PYTHONPATH OMP_NUM_THREADS=12 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/requant.py build --result_dir $d \
    --caption_file $REF/$CAPF --slot2_field $FIELD --out stageRA/requant/${ds}_base_s$s.pkl > stageRA/requant/build_${ds}_s$s.log 2>&1; }
one() { local ds=$1 s=$2 d=$3 v=$4 k=$5 o n; cfg $ds; o=stageRA/requant/out/$v/$k; mkdir -p $o; n=${ds}_base_s$s; [ -s $o/$n.json ] && return 0
  local W="$PY stageRA/requant.py score --fit stageRA/requant/$n.pkl --variant $v --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    gstrat) timeout 3600 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f cfg build one; export PY C ENVR
xargs -P 3 -L 1 bash -c 'build "$0" "$1" "$2"' < stageRA/codonmap/runs.txt
echo "fits: $(ls $O/*_base_s4[234].pkl | wc -l) of 9"
: > $O/jobs.txt; while read -r ds s d; do for v in MAJ BIJ; do for k in mideval decoding gstrat; do echo "$ds $s $d $v $k" >> $O/jobs.txt; done; done; done < stageRA/codonmap/runs.txt
xargs -P 16 -L 1 bash -c 'one "$0" "$1" "$2" "$3" "$4"' < $O/jobs.txt; rc=$?
n=$(ls $O/out/*/*/*_base_s4[234].json 2>/dev/null | wc -l); f=$(grep -L "re-quantised [1-9]" $O/out/*/*/*.log 2>/dev/null | wc -l)
echo "scored $n of 54; logs where re-quantisation never applied: $f"; [ "$n" -eq 54 ] && [ "$f" -eq 0 ] || rc=1; exit $rc
