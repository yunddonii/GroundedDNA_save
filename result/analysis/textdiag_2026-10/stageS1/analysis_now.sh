#!/usr/bin/env bash
# One-off analysis while the last COCO cells train (2026-10-09 ~07:10 KST). CPU only, read-only on run dirs.
#  (a) slot_structure.py on every finished S1 Flickr/NUS run (4 parallel groups)
#  (b) S2-0 scene-axis scoring of the finished Flickr/NUS cells and their S1b bases -> stageS2r/a3v2_scene (official dir;
#      post_s20.sh skips existing outputs and starts only after the COCO S2-0 cells finish)
#  (c) S1 COCO cells finished so far: a3_v2, d4d6, D7c, slot_structure -> scratch dir (the official COCO scoring stays with s1_post)
set -u; cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S1=$TD/stageS1; S2=$TD/stageS2r; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
B1=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009
B2=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2r0_scene_slot_20261009
SCR=$S1/scratch_coco_now; mkdir -p $S1/slot_structure $SCR/a3v2 $SCR/d4d6 $SCR/d7c $S2/a3v2_scene
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
pids=(); rc=0
# (a)
awk '($1=="flickr25k"||$1=="nus") && $2 ~ /^S1[bd]_N/ {print $4}' $B1/eval_runs.txt > $S1/slot_structure/runs_fn.txt
split -n l/4 -d $S1/slot_structure/runs_fn.txt $S1/slot_structure/part_
for p in $S1/slot_structure/part_0*; do
  nice -n 10 $ENVR $PY $S1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!)
done
# (b)
scene() { local ds=$1; shift; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(basename "$d" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')
    [ -s "$S2/a3v2_scene/$n.json" ] && continue
    nice -n 10 $ENVR $PY $S2/a3_v2_scene.py --result_dir "$d" --out "$S2/a3v2_scene/$n.json" "$@" > "$S2/a3v2_scene/$n.log" 2>&1 || r=1
  done; return $r; }
{ awk '$1=="flickr25k" && $2=="S20_N4" {print $4}' $B2/eval_runs.txt; awk '$1=="flickr25k" && $2=="S1b_N4" {print $4}' $B1/eval_runs.txt; } | \
  scene flickr --caption_file $PWD/cache_eval/flickr25k_v4_train_plus_evaldb.jsonl --reference_text_cache $PWD/$S2/ref_scene4_flickr --extra_rows_from_caption_file --oracle_mix 0.0 0.3 1.0 & pids+=($!)
{ awk '$1=="nus" && $2=="S20_N4" {print $4}' $B2/eval_runs.txt; awk '$1=="nus" && $2=="S1b_N4" {print $4}' $B1/eval_runs.txt; } | \
  scene nus --reference_text_cache /home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_scene4 & pids+=($!)
# (c)
awk '$1=="coco" && $2 ~ /^S1[bd]_N/ {print $4}' $B1/eval_runs.txt > $SCR/runs.txt
while read -r d; do n=$(basename "$d" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')
  ( nice -n 10 $ENVR $PY $TD/a3_v2.py --result_dir "$d" --out $SCR/a3v2/$n.json --reference_text_cache /data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens > $SCR/a3v2/$n.log 2>&1 || exit 1
    nice -n 10 $ENVR $PY $TD/d4d6_train_vs_deploy.py --result_dir "$d" --out $SCR/d4d6/$n.json --boot 1000 > $SCR/d4d6/$n.log 2>&1 || exit 1
    nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out $SCR/d7c/$n.json "$d" > $SCR/d7c/$n.log 2>&1 || exit 1 ) & pids+=($!)
done < $SCR/runs.txt
nice -n 10 $ENVR $PY $S1/slot_structure.py --out $SCR/slot_structure_coco.json $(cat $SCR/runs.txt) > $SCR/slot_structure_coco.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "analysis_now rc=$rc $(date '+%F %T')"; exit "$rc"
