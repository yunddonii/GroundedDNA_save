#!/usr/bin/env bash
# Stage K1' post-processing (rules: stageK1/PREREGISTRATION.md). Bounded waits for the chain and the 12 queues; then, on the
# 30 arm runs: A3 v2 with the stratified readings (precheck/global_stratified.py; plain axes + V5b reference for the S1v
# family, S2 axes + v3 reference for the S2c family), d4d6, D7c, slot structure, the label-based secondary endpoint (arms and
# the 6 gate-ON base runs); then summarize_k1.py, pruning of best copies of finished runs, bundle copies, digest check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageK1; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
C=/home/yschoi/gdna_cache_dense; V=/data/yschoi/groundeddna_cache_v6prov
rc=0; t0=$(date +%s)
for q in k1_chain k1_qA0 k1_qA1 k1_qA2 k1_qA3 k1_qA4 k1_qA5 k1_qB0 k1_qB1 k1_qB2 k1_qB3 k1_qB4 k1_qB5; do
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 36000 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "$q rc != 0"; rc=1; }
done
mkdir -p $S/gstrat $S/d4d6 $S/d7c $S/labels $S/lists
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$2 ~ /^S1v(G0|K1t|K1tG0|K1d|K1dG0)_N39$/ {print $4}' $B/eval_runs.txt > $S/lists/s1v_family.txt
awk '$2 ~ /^S2c(G0|K1t|K1tG0|K1d|K1dG0)_N39$/ {print $4}' $B/eval_runs.txt > $S/lists/s2c_family.txt
cat $S/lists/s1v_family.txt $S/lists/s2c_family.txt > $S/lists/all.txt
awk '$2=="S1v_N39" {print $4}' /home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/eval_runs.txt > $S/lists/base_s1v.txt
awk '$2=="S2c_N39" {print $4}' /home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt > $S/lists/base_s2c.txt
echo "arm runs: $(wc -l < $S/lists/all.txt) (S1v family $(wc -l < $S/lists/s1v_family.txt), S2c family $(wc -l < $S/lists/s2c_family.txt))"
loop() {  # $1 = list, $2 = out dir, $3 = log tag, rest = command prefix (run dir appended as --result_dir ... --out ...)
  local list=$1 out=$2 tag=$3; shift 3; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d"); [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
pids=()
split -n l/3 -d $S/lists/s1v_family.txt $S/lists/s1v_part_; split -n l/3 -d $S/lists/s2c_family.txt $S/lists/s2c_part_
for p in $S/lists/s1v_part_0*; do
  loop $p $S/gstrat gstrat $PY $P/global_stratified.py --axes plain --boot 300 --oracle_mix 0.0 1.0 --reference_text_cache $V/mscoco_clip_tokens & pids+=($!); done
for p in $S/lists/s2c_part_0*; do
  loop $p $S/gstrat gstrat $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 \
    --caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap & pids+=($!); done
loop $S/lists/s1v_family.txt $S/d4d6 d4d6 $PY $TD/d4d6_train_vs_deploy.py --boot 1000 & pids+=($!)
loop $S/lists/s2c_family.txt $S/d4d6 d4d6 $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!)
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c/$n.json" "$d" > "$S/d7c/$n.log" 2>&1 || r=1
  done < $S/lists/all.txt; exit $r ) & pids+=($!)
cat $S/lists/all.txt $S/lists/base_s1v.txt $S/lists/base_s2c.txt > $S/lists/labels.txt
split -n l/2 -d $S/lists/labels.txt $S/lists/labels_part_
for p in $S/lists/labels_part_0*; do loop $p $S/labels labels $PY $S/label_codon_agreement.py & pids+=($!); done
split -n l/2 -d $S/lists/all.txt $S/lists/ss_part_
for p in $S/lists/ss_part_0*; do
  timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY -c "import glob, json; R = {}
for p in sorted(glob.glob('$S/lists/ss_part_0*.json')): R.update(json.load(open(p)))
json.dump(R, open('$S/slot_structure_k1.json', 'w'), indent=1); print(len(R), 'K1 runs in slot structure')" || rc=1
$PY $S/summarize_k1.py > $S/summarize_k1.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_k1.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/gstrat $B/d4d6 $B/d7c $B/labels
cp $S/gstrat/*.json $B/gstrat/ 2>/dev/null; cp $S/d4d6/*.json $B/d4d6/ 2>/dev/null; cp $S/d7c/*.json $B/d7c/ 2>/dev/null; cp $S/labels/*.json $B/labels/ 2>/dev/null
cp $S/SUMMARY.md $S/summary_k1.json $S/summarize_k1.log $S/slot_structure_k1.json $S/prune_manifest_k1.tsv $S/suite_summary.txt $S/suite_failed.txt \
   $S/gate.log $S/smoke.log $S/*.py $S/*.sh $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged after the batch: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_k1cells rc=$rc $(date '+%F %T')"
exit "$rc"
