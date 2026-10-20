#!/usr/bin/env bash
# S2 cells post-processing (rules: stageS2/PREREGISTRATION.md, amendments 3-4). Bounded waits for the chain and the 12
# queues; then A3 (v3 reference, slot 4 = scene, head-noun rule) for S2c, S2n and the S1b base; d4d6 and slot structure for
# the S2 runs; D7c on COCO; the colour-risk test; summary; pruning of best copies of finished S2 runs; bundle; digest check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageS2
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
B1=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
rc=0; t0=$(date +%s)
for q in s2_chain2 s2_qA0 s2_qA1 s2_qA2 s2_qA3 s2_qA4 s2_qA5 s2_qB0 s2_qB1 s2_qB2 s2_qB3 s2_qB4 s2_qB5; do  # amendment 5: chain restarted as s2_chain2
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 36000 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi
    sleep 60
  done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "$q rc != 0"; rc=1; }
done
mkdir -p $S/a3v2_s2 $S/d4d6 $S/d7c $S/lists
{ awk '$2 ~ /^S2[cn]_N/' $B/eval_runs.txt; awk '($1=="flickr25k"||$1=="nus") && ($2=="S1b_N4"||$2=="S1b_N9")' $B1/eval_runs.txt
  awk '$1=="coco" && ($2=="S1b_N39"||$2=="S1b_N44")' $B1/eval_runs.txt; } > $S/lists/score_all.txt
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
a3() {  # $1 = list, rest = args
  local list=$1; shift; local r=0
  while read -r ds arm seed d; do [ -z "$d" ] && continue; n=$(nm "$d")
    [ -s "$S/a3v2_s2/$n.json" ] && continue
    nice -n 10 $ENVR $PY $S/a3_v2_s2.py --result_dir "$d" --out "$S/a3v2_s2/$n.json" "$@" > "$S/a3v2_s2/$n.log" 2>&1 || { echo "a3 $n failed"; r=1; }
  done < "$list"; return $r; }
C=/home/yschoi/gdna_cache_dense
pids=()
for ds in flickr25k nus coco; do
  cache=$([ $ds = flickr25k ] && echo $C/flickr25k_clip_tokens_s1_s2cap || ([ $ds = nus ] && echo $C/nuswide_clip_tokens_s1_s2cap || echo $C/mscoco_clip_tokens_s1_s2cap))
  awk -v d=$ds '$1==d' $S/lists/score_all.txt > $S/lists/a3_$ds.txt
  split -n l/2 -d $S/lists/a3_$ds.txt $S/lists/a3_${ds}_part_
  for p in $S/lists/a3_${ds}_part_0*; do
    if [ $ds = flickr25k ]; then
      a3 $p --caption_file $cache/captions_s2v3.jsonl --reference_text_cache $cache --extra_rows_from_caption_file --oracle_mix 0.0 0.3 1.0 & pids+=($!)
    else
      a3 $p --caption_file $cache/captions_s2v3.jsonl --reference_text_cache $cache & pids+=($!)
    fi
  done
done
awk '$2 ~ /^S2[cn]_N/ {print $4}' $B/eval_runs.txt > $S/lists/s2_runs.txt
split -n l/4 -d $S/lists/s2_runs.txt $S/lists/d4d6_part_
for p in $S/lists/d4d6_part_0*; do
  ( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d4d6/$n.json" ] && continue
      nice -n 10 $ENVR $PY $S/d4d6_s2.py --result_dir "$d" --out "$S/d4d6/$n.json" --boot 1000 > "$S/d4d6/$n.log" 2>&1 || r=1; done < $p; exit $r ) & pids+=($!)
done
( r=0; for d in $(awk '$1=="coco" && $2 ~ /^S2[cn]_N/ {print $4}' $B/eval_runs.txt); do n=$(nm "$d"); [ -s "$S/d7c/$n.json" ] && continue
    nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c/$n.json" "$d" > "$S/d7c/$n.log" 2>&1 || r=1; done; exit $r ) & pids+=($!)
split -n l/2 -d $S/lists/s2_runs.txt $S/lists/ss_part_
for p in $S/lists/ss_part_0*; do
  nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!)
done
for ds in flickr25k nus coco; do
  cache=$([ $ds = flickr25k ] && echo $C/flickr25k_clip_tokens_s1_s2cap || ([ $ds = nus ] && echo $C/nuswide_clip_tokens_s1_s2cap || echo $C/mscoco_clip_tokens_s1_s2cap))
  rl=$(awk -v d=$ds '$1==d {print $4}' $S/lists/score_all.txt)
  nice -n 10 $ENVR $PY $S/colour_risk.py --captions $cache/captions_s2v3.jsonl --out $S/colour_risk_$ds.json $rl > $S/colour_risk_$ds.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY -c "import glob, json; R = {}
for p in sorted(glob.glob('$S/lists/ss_part_0*.json')): R.update(json.load(open(p)))
json.dump(R, open('$S/slot_structure_s2.json', 'w'), indent=1); print(len(R), 'S2 runs in slot structure')" || rc=1
$PY $S/summarize_s2.py > $S/summarize_s2.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_s2.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/a3v2_s2 $B/d4d6 $B/d7c
cp $S/a3v2_s2/*.json $B/a3v2_s2/ 2>/dev/null; cp $S/d4d6/*.json $B/d4d6/ 2>/dev/null; cp $S/d7c/*.json $B/d7c/ 2>/dev/null
cp $S/SUMMARY.md $S/summary_s2.json $S/summarize_s2.log $S/colour_risk_*.json $S/slot_structure_s2.json $S/prune_manifest_s2.tsv \
   $S/pilot*_*.json $S/strip_*.json $S/full_gates_*.json $S/*.py $S/*.sh $S/prompt_s2_v*.txt $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_s2cells rc=$rc $(date '+%F %T')"
exit "$rc"
