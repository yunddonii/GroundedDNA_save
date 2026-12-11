#!/usr/bin/env bash
# Stage K1 addendum-3 post-processing (K1d0 stability; digests vs the stageT12 pin = the running tree). Bounded waits for the 12 queues k1d_q*; then on the 36 arm runs AND the S2c
# base runs of the same lengths: A3 v2 (S2 axes, v3 reference) with the stratified readings -> stageK1/gstrat_d, d4d6 (S2 axes)
# -> d4d6_d, labels -> labels_d, slot structure -> slot_structure_k1d.json, D7c on COCO -> d7c_d; summarize_k1d.py; prune; bundle;
# digest check. Exit 1 on any failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageK1; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012
S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
for g in 0 1 2 3 4 5; do for x in A B; do q=k1d_q$x$g
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 36000 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "$q rc != 0"; rc=1; }
done; done
mkdir -p $S/gstrat_d $S/d4d6_d $S/d7c_d $S/labels_d $S/lists_d
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
for ds in coco nus flickr25k; do
  { awk -v d=$ds '$1==d && $2 ~ /^S2c(K1d0)_N/ {print $4}' $B/eval_runs.txt
    awk -v d=$ds '$1==d && (($2=="S2c_N44" && d=="coco") || ($2 ~ /^S2c_N(4|9)$/ && d=="nus") || ($2=="S2c_N4" && d=="flickr25k")) {print $4}' $S2B/eval_runs.txt; } > $S/lists_d/$ds.txt
done
cat $S/lists_d/coco.txt $S/lists_d/nus.txt $S/lists_d/flickr25k.txt > $S/lists_d/all.txt
echo "runs to score: $(wc -l < $S/lists_d/all.txt) (coco $(wc -l < $S/lists_d/coco.txt), nus $(wc -l < $S/lists_d/nus.txt), flickr $(wc -l < $S/lists_d/flickr25k.txt))"
loop() { local list=$1 out=$2 tag=$3; shift 3; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d"); [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
pids=()
ref() { case $1 in coco) echo mscoco;; nus) echo nuswide;; flickr25k) echo flickr25k;; esac; }
for ds in coco nus flickr25k; do rds=$(ref $ds); split -n l/2 -d $S/lists_d/$ds.txt $S/lists_d/${ds}_part_
  extra=""; [ $ds = flickr25k ] && extra="--extra_rows_from_caption_file"
  for p in $S/lists_d/${ds}_part_0*; do
    loop $p $S/gstrat_d gstrat $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 \
      --caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap $extra & pids+=($!); done
done
split -n l/3 -d $S/lists_d/all.txt $S/lists_d/d4_part_
for p in $S/lists_d/d4_part_0*; do loop $p $S/d4d6_d d4d6 $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!); done
split -n l/2 -d $S/lists_d/all.txt $S/lists_d/lab_part_
for p in $S/lists_d/lab_part_0*; do loop $p $S/labels_d labels $PY $S/label_codon_agreement.py & pids+=($!); done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d7c_d/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c_d/$n.json" "$d" > "$S/d7c_d/$n.log" 2>&1 || r=1
  done < $S/lists_d/coco.txt; exit $r ) & pids+=($!)
split -n l/2 -d $S/lists_d/all.txt $S/lists_d/ss_part_
for p in $S/lists_d/ss_part_0*; do timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY -c "import glob, json; R = {}
for p in sorted(glob.glob('$S/lists_d/ss_part_0*.json')): R.update(json.load(open(p)))
json.dump(R, open('$S/slot_structure_k1d.json', 'w'), indent=1); print(len(R), 'runs in slot structure')" || rc=1
$PY $S/summarize_k1d.py > $S/summarize_k1d.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_k1d.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/gstrat_d $B/d4d6_d $B/d7c_d $B/labels_d
cp $S/gstrat_d/*.json $B/gstrat_d/ 2>/dev/null; cp $S/d4d6_d/*.json $B/d4d6_d/ 2>/dev/null; cp $S/d7c_d/*.json $B/d7c_d/ 2>/dev/null; cp $S/labels_d/*.json $B/labels_d/ 2>/dev/null
cp $S/SUMMARY_D.md $S/summary_k1d.json $S/summarize_k1d.log $S/slot_structure_k1d.json $S/prune_manifest_k1d.tsv $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $TD/stageT12/SOURCE_DIGESTS.txt > $S/source_digest_recheck_d.txt 2>&1 ); d=$?
echo "source digests unchanged after the follow-up: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_d.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck_d.txt $B/
echo "post_k1d rc=$rc $(date '+%F %T')"
exit "$rc"
