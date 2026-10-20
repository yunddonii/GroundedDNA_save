#!/usr/bin/env bash
# S2-0 post-processing (rules: stageS2r/PREREGISTRATION.md). Waits (bounded) for the six S2-0 queues, then scores the
# S2-0 runs AND the S1b base runs at the same length with the scene-axis A3 wrapper (three datasets in parallel),
# summarises, and copies the outputs to the bundle. Exit status = 1 if any queue or scoring step failed.
# Usage: post_s20.sh
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S2=$TD/stageS2r
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2r0_scene_slot_20261009
B1=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
rc=0; t0=$(date +%s)
for q in s20_smoke s20_q0 s20_q1 s20_q2 s20_q3 s20_q4 s20_q5; do
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 14400 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi
    sleep 30
  done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "queue $q rc != 0"; rc=1; }
done
mkdir -p $S2/a3v2_scene $S2/lists
# S2-0 runs + the S1b base runs at the same length (Flickr/NUS N4, COCO N39)
{ awk '$2 ~ /^S20_N/' $B/eval_runs.txt; awk '($1=="flickr25k" && $2=="S1b_N4") || ($1=="nus" && $2=="S1b_N4") || ($1=="coco" && $2=="S1b_N39")' $B1/eval_runs.txt; } > $S2/lists/all.txt
score() {  # $1 = list file, rest = a3 arguments
  local list=$1; shift; local r=0
  while read -r ds arm seed d; do
    [ -z "$d" ] && continue
    name=$(basename "$d" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')
    [ -s "$S2/a3v2_scene/$name.json" ] && { echo "$name skip"; continue; }
    nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 \
      $PY $S2/a3_v2_scene.py --result_dir "$d" --out "$S2/a3v2_scene/$name.json" "$@" > "$S2/a3v2_scene/$name.log" 2>&1
    c=$?; echo "$name rc=$c"; [ "$c" -eq 0 ] || r=1
  done < "$list"
  return "$r"
}
awk '$1=="flickr25k"' $S2/lists/all.txt > $S2/lists/flickr.txt
awk '$1=="nus"' $S2/lists/all.txt > $S2/lists/nus.txt
awk '$1=="coco"' $S2/lists/all.txt > $S2/lists/coco.txt
pids=()
score $S2/lists/flickr.txt --caption_file $PWD/cache_eval/flickr25k_v4_train_plus_evaldb.jsonl --reference_text_cache $PWD/$S2/ref_scene4_flickr \
  --extra_rows_from_caption_file --oracle_mix 0.0 0.3 1.0 & pids+=($!)
score $S2/lists/nus.txt --reference_text_cache /home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_scene4 & pids+=($!)
score $S2/lists/coco.txt --reference_text_cache /home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_scene4 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S2/summarize_s20.py > $S2/summarize_s20.log 2>&1 || rc=1
cp $S2/SUMMARY_S20.md $S2/summary_s20.json $S2/summarize_s20.log $B/ 2>/dev/null
mkdir -p $B/a3v2_scene && cp $S2/a3v2_scene/*.json $B/a3v2_scene/ 2>/dev/null
echo "post_s20 rc=$rc $(date '+%F %T')"
exit "$rc"
