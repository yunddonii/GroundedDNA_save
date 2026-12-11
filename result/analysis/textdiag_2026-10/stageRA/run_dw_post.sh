#!/usr/bin/env bash
# Addendum DW seed-42 scoring (2026-11-01): waits for the three DW cells, then scores each final checkpoint on the same global-first DNA as the parents:
# offline_mideval + codon_word_decoding (under postbio BIOG), codon_distance_sharing (global_stratified + near-codon), collision_decomp (U, pair collision,
# validity / length); then summarize_dw.py. CPU; bounded waits; "N of N"; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/dw; R=/home/yschoi/GroundedDNA/result; RUNS=/data/yschoi/gdna_p3exec_authority/runs
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
rc=0; t0=$(date +%s)
for s in dw_coco42 dw_nus42 dw_flickr42; do
  until grep -q '^rc=' $RUNS/$s.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT $s"; exit 1; }; sleep 60; done
  grep -q '^rc=0' $RUNS/$s.status || { echo "$s rc != 0"; rc=1; }
done
: > $O/runs.txt
for spec in "coco|td1_coco_V6c1fK64apG0PSLT10W15DW_N44_s42|e044" "nus|td1_nus_V6fK64apG0PSDW_N9_s42|e009" "flickr25k|td1_flickr_V6fK64apG0PSDW_N9_s42|e009"; do
  IFS='|' read -r ds tag e <<< "$spec"; d=$(ls -d $R/*_${tag}+bs* 2>/dev/null | head -1)/epoch_ckpt/$e
  [ -d "$d" ] && echo "${ds}_DW_s42 $d" >> $O/runs.txt || { echo "missing final $tag $e"; rc=1; }
done
echo "finals: $(wc -l < $O/runs.txt) of 3"
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
one() { local n=$1 d=$2 k=$3 ds o; ds=${n%%_*}; cfg $ds; o=$O/out/$k; mkdir -p $o $o/gstrat; [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f cfg one; export PY C ENVR O
: > $O/jobs.txt; while read -r n d; do for k in mideval decoding near collision; do echo "$n $d $k" >> $O/jobs.txt; done; done < $O/runs.txt
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2"' < $O/jobs.txt || rc=1
for k in mideval decoding near collision; do n=$(ls $O/out/$k/*_DW_s42.json 2>/dev/null | wc -l); echo "scored $k: $n of 3"; [ "$n" -eq 3 ] || rc=1; done
f=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/out/{mideval,decoding}/*.log 2>/dev/null | wc -l); echo "BIOG wrapper logs without deployment forwards: $f"; [ "$f" -eq 0 ] || rc=1
( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet result/analysis/textdiag_2026-10/stageV6/SOURCE_DIGESTS_amend21.txt ) && echo "amend21 still holds" || { echo "source changed since amend21"; rc=1; }
$PY stageRA/summarize_dw.py > $O/summarize_dw.log 2>&1 || rc=1; tail -4 $O/summarize_dw.log
echo "dw_post rc=$rc $(date '+%F %T')"; exit "$rc"
