#!/usr/bin/env bash
# S2 secondary reading (pre-registered in stageS2/PREREGISTRATION.md "Training cells and endpoints": "the old captions as a
# secondary reading"; not run by post_s2cells.sh). A3 v2 with slot 4 = scene (stageS2r/a3_v2_scene.py) and the OLD captions
# (V4 Flickr/NUS, V5b COCO, scene field in slot 4) as the reference, with exactly the arguments of the S2-0 scoring
# (stageS2r/post_s20.sh), for every S2c/S2n run and every S1b base run (both lengths). CPU only. Output stageS2/a3v2_oldref/.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS2; O=$S/a3v2_oldref; L=$S/lists_oldref; mkdir -p $O $L
B2=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
B1=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
{ awk '$2 ~ /^S2[cn]_N/' $B2/eval_runs.txt; awk '$2 ~ /^S1b_N/' $B1/eval_runs.txt; } > $L/all.txt
score() {  # $1 = list, rest = args
  local list=$1; shift; local r=0
  while read -r d; do [ -z "$d" ] && continue
    n=$(basename "$d" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'); [ -s "$O/$n.json" ] && continue
    nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 \
      $PY $TD/stageS2r/a3_v2_scene.py --result_dir "$d" --out "$O/$n.json" "$@" > "$O/$n.log" 2>&1 || { echo "a3 $n failed"; r=1; }
  done < "$list"; return $r; }
pids=(); rc=0
for ds in flickr25k nus coco; do
  awk -v d=$ds '$1==d {print $4}' $L/all.txt > $L/$ds.txt
  split -n l/2 -d $L/$ds.txt $L/${ds}_part_
  for p in $L/${ds}_part_0*; do
    case $ds in
      flickr25k) score $p --caption_file $PWD/cache_eval/flickr25k_v4_train_plus_evaldb.jsonl --reference_text_cache $PWD/$TD/stageS2r/ref_scene4_flickr \
                   --extra_rows_from_caption_file --oracle_mix 0.0 0.3 1.0 & pids+=($!) ;;
      nus) score $p --reference_text_cache /home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_scene4 & pids+=($!) ;;
      coco) score $p --reference_text_cache /home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_scene4 & pids+=($!) ;;
    esac
  done
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "$(ls $O/*.json 2>/dev/null | wc -l) of $(wc -l < $L/all.txt) runs scored"
echo "secondary_oldref rc=$rc $(date '+%F %T')"
exit "$rc"
