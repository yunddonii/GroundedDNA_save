#!/usr/bin/env bash
# Addendum GATE G7 / G4b: build offline codon tables for the 9 v6 base finals, then score REPAIR-all, GEOM-all, GEOM-global (global-first DNA)
# with offline_mideval, codon_word_decoding and global_stratified; CPU pool; "N of N" counts. The CURRENT control passed on COCO s42 (S4 .5034 exact).
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/codonmap; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
: > $O/runs.txt
for spec in "coco V6c1fK64apG0PS 44" "nus V6fK64apG0PS 9" "flickr25k V6fK64apG0PS 9"; do set -- $spec
  for s in 42 43 44; do d=$(awk -v ds=$1 -v a=$2_N$3 -v s=$s '$1==ds && $2==a && $3==s {print $4}' $B/eval_runs.txt | sort -u | head -1)/epoch_ckpt/$(printf e%03d $3)
    [ -d "$d" ] || { echo "missing $d"; exit 1; }; echo "$1 $s $d" >> $O/runs.txt; done; done
while read -r ds s d; do [ -s $O/${ds}_base_s$s.npz ] || $ENVR $PY stageRA/codon_map.py build --result_dir $d --out $O/${ds}_base_s$s.npz > $O/build_${ds}_s$s.log 2>&1 || { echo "build failed $ds $s"; exit 1; }; done < $O/runs.txt
echo "tables: $(ls $O/*_base_s4[234].npz | wc -l) of 9"
: > $O/jobs.txt
while read -r ds s d; do for v in "REPAIR all" "GEOM all" "GEOM global"; do for k in mideval decoding gstrat; do echo "$ds $s $d $v $k" >> $O/jobs.txt; done; done; done < $O/runs.txt
one() { local ds=$1 s=$2 d=$3 v=$4 sl=$5 k=$6 REF CAPF AXES FIELD EXTRA="" o
  case $ds in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac
  o=stageRA/codonmap/out/${v}_${sl}/$k; mkdir -p $o; local n=${ds}_base_s$s; [ -s $o/$n.json ] && return 0
  local W="$PY stageRA/codon_map.py score --map stageRA/codonmap/${ds}_base_s$s.npz --variant $v --slots $sl --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    gstrat) timeout 3600 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f one; export PY C ENVR
xargs -P 16 -L 1 bash -c 'one "$0" "$1" "$2" "$3" "$4" "$5"' < $O/jobs.txt; rc=$?
n=$(ls $O/out/*/*/*_base_s4[234].json 2>/dev/null | wc -l); f=$(grep -L "deployment forwards patched [1-9]" $O/out/*/*/*.log 2>/dev/null | wc -l)
echo "scored $n of 81; logs where the table never applied: $f"; [ "$n" -eq 81 ] && [ "$f" -eq 0 ] || rc=1
exit $rc
