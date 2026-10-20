#!/usr/bin/env bash
# Score Stage S1v cells (rules: stageS1v/PREREGISTRATION.md; same tools and arguments as S1). CPU only.
#   a3_v2 : Flickr25K on 2,000 rows exactly as Stage 3 (score_list.sh arguments);
#           NUS-WIDE / MS-COCO on all validation rows as Stage 3 (a3v2_nuscoco), with the SOURCE cache named as the
#           text reference (the S1 cache's text rows are byte-identical to it; named explicitly so the reference is
#           literally the same file as in Stage 3).
#   d4d6  : every run.
#   D7c   : MS-COCO runs (stageS0/d7c_router_mass.py; maps compact-cache rows back to source rows).
# The three a3_v2 lists, d4d6 and D7c run concurrently. Usage: score_s1.sh <eval_runs.txt> (lines "<ds> <arm> <seed> <run dir>")
set -u; cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S1=$TD/stageS1v; RUNS=$1; mkdir -p $S1/a3v2 $S1/d4d6 $S1/d7c $S1/lists
tagname() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$1=="flickr25k" && $2 ~ /^S1v_N/ {print $4}' "$RUNS" > $S1/lists/flickr.txt
awk '$1=="nus" && $2 ~ /^S1v_N/ {print $4}' "$RUNS" > $S1/lists/nus.txt
awk '$1=="coco" && $2 ~ /^S1v_N/ {print $4}' "$RUNS" > $S1/lists/coco.txt
cat $S1/lists/flickr.txt $S1/lists/nus.txt $S1/lists/coco.txt > $S1/lists/all.txt
pids=()
if [ -s $S1/lists/flickr.txt ]; then
  bash $TD/d0/run_batch.sh $S1/lists/flickr.txt $S1/a3v2 --caption_file $PWD/cache_eval/flickr25k_v4_train_plus_evaldb.jsonl \
    --reference_text_cache $PWD/cache_eval/ref_text_flickr_v4_plus_evaldb --extra_rows_from_caption_file --oracle_mix 0.0 0.3 1.0 &
  pids+=($!)
fi
if [ -s $S1/lists/nus.txt ]; then
  bash $TD/d0/run_batch.sh $S1/lists/nus.txt $S1/a3v2 --reference_text_cache /data/yschoi/groundeddna_cache_v6prov/nuswide_clip_tokens & pids+=($!)
fi
if [ -s $S1/lists/coco.txt ]; then
  bash $TD/d0/run_batch.sh $S1/lists/coco.txt $S1/a3v2 --reference_text_cache /data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens & pids+=($!)
fi
for l in flickr nus coco; do
  [ -s $S1/lists/$l.txt ] && { bash $TD/d4d6/run_batch.sh $S1/lists/$l.txt $S1/d4d6 & pids+=($!); }
done
if [ -s $S1/lists/coco.txt ]; then
  todo=()
  while read -r d; do [ -s "$S1/d7c/$(tagname "$d").json" ] || todo+=("$d"); done < $S1/lists/coco.txt
  ( r=0
    for d in "${todo[@]}"; do
      nice -n 10 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 \
        /home/yschoi/.conda/envs/dna_hashing/bin/python $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz \
        --out "$S1/d7c/$(tagname "$d").json" "$d" > "$S1/d7c/$(tagname "$d").log" 2>&1
      c=$?; echo "d7c $(tagname "$d") rc=$c"; [ "$c" -eq 0 ] || r=1
    done
    exit "$r" ) & pids+=($!)
fi
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "score_s1 rc=$rc"
exit "$rc"
