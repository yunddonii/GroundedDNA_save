#!/usr/bin/env bash
# Stage T1/T2 post-processing. Bounded waits for the chain and the 12 queues; then on the 12 arm runs: A3 v2 (S2 axes, v3
# reference) with the stratified readings -> stageT12/gstrat, d4d6 (S2 axes), D7c, labels (evaluation only), slot structure;
# summarize_t12.py; prune best copies; bundle; digest check. Exit 1 on any failure.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageT12; P=$TD/precheck; K=$TD/stageK1
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
for q in t12_chain t12_qA0 t12_qA1 t12_qA2 t12_qA3 t12_qA4 t12_qA5 t12_qB0 t12_qB1 t12_qB2 t12_qB3 t12_qB4 t12_qB5; do
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 36000 ]; then echo "TIMEOUT waiting for $q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "$q rc != 0"; rc=1; }
done
mkdir -p $S/gstrat $S/d4d6 $S/d7c $S/labels $S/lists
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$2 ~ /^S2c(T1a|T1b|T2a|T2b)_N39$/ {print $4}' $B/eval_runs.txt > $S/lists/all.txt; echo "arm runs: $(wc -l < $S/lists/all.txt)"
loop() { local list=$1 out=$2 tag=$3; shift 3; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d"); [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
pids=(); split -n l/3 -d $S/lists/all.txt $S/lists/part_
for p in $S/lists/part_0*; do
  loop $p $S/gstrat gstrat $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 \
    --caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap & pids+=($!)
  loop $p $S/d4d6 d4d6 $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!)
  loop $p $S/labels labels $PY $K/label_codon_agreement.py & pids+=($!)
done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c/$n.json" "$d" > "$S/d7c/$n.log" 2>&1 || r=1
  done < $S/lists/all.txt; exit $r ) & pids+=($!)
timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $S/slot_structure_t12.json $(cat $S/lists/all.txt) > $S/slot_structure_t12.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S/summarize_t12.py > $S/summarize_t12.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_t12.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/gstrat $B/d4d6 $B/d7c $B/labels
cp $S/gstrat/*.json $B/gstrat/ 2>/dev/null; cp $S/d4d6/*.json $B/d4d6/ 2>/dev/null; cp $S/d7c/*.json $B/d7c/ 2>/dev/null; cp $S/labels/*.json $B/labels/ 2>/dev/null
cp $S/SUMMARY.md $S/summary_t12.json $S/summarize_t12.log $S/slot_structure_t12.json $S/prune_manifest_t12.tsv $S/suite_summary.txt $S/gate.log $S/smoke.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged after the batch: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt; [ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_t12 rc=$rc $(date '+%F %T')"; exit "$rc"
