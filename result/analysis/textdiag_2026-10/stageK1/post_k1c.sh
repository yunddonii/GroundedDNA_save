#!/usr/bin/env bash
# Stage K1' addendum-2 post-processing: bounded waits for the 12 queues k1c_q*; then on the 12 arm runs (+ the S2n N39 base runs
# for labels): A3 v2 (S2 axes, v3 reference) with stratified readings -> gstrat_c, d4d6 (S2 axes) -> d4d6_c, labels -> labels_c,
# D7c -> d7c_c, slot structure -> slot_structure_k1c.json; summarize_k1c.py; prune; bundle; digest check (stageK1 pin).
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageK1; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012; S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
for g in 0 1 2 3 4 5; do for x in A B; do q=k1c_q$x$g
  until grep -q '^rc=' "$RUNS/$q.status" 2>/dev/null; do if [ $(( $(date +%s) - t0 )) -gt 36000 ]; then echo "TIMEOUT $q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/$q.status" 2>/dev/null || { echo "$q rc != 0"; rc=1; }
done; done
mkdir -p $S/gstrat_c $S/d4d6_c $S/d7c_c $S/labels_c $S/lists_c
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$2 ~ /^(S2cK1d0|S2cK1dDV|S2cK1dT1b|S2nK1d)_N39$/ {print $4}' $B/eval_runs.txt > $S/lists_c/all.txt
awk '$2 ~ /^(S2cK1d0|S2cK1dDV|S2cK1dT1b)_N39$/ {print $4}' $B/eval_runs.txt > $S/lists_c/s2c.txt
awk '$2 == "S2nK1d_N39" {print $4}' $B/eval_runs.txt > $S/lists_c/s2n.txt
awk '$2 == "S2n_N39" {print $4}' $S2B/eval_runs.txt > $S/lists_c/base_s2n.txt
echo "arm runs: $(wc -l < $S/lists_c/all.txt)"
loop() { local list=$1 out=$2 tag=$3; shift 3; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d"); [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
pids=()
for ds in s2c s2n; do suf=$([ $ds = s2c ] && echo _s2cap || echo _s2capn); cap=$([ $ds = s2c ] && echo captions_s2v3.jsonl || echo captions_s2v3nc.jsonl)
  split -n l/3 -d $S/lists_c/$ds.txt $S/lists_c/${ds}_part_
  for p in $S/lists_c/${ds}_part_0*; do
    # reference = the v3 captions for every arm (as the S2 stage; colour words never define a noun pair)
    loop $p $S/gstrat_c gstrat $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 \
      --caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap & pids+=($!)
  done
done
split -n l/3 -d $S/lists_c/all.txt $S/lists_c/d4_part_
for p in $S/lists_c/d4_part_0*; do loop $p $S/d4d6_c d4d6 $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!); done
cat $S/lists_c/all.txt $S/lists_c/base_s2n.txt > $S/lists_c/labels.txt; split -n l/2 -d $S/lists_c/labels.txt $S/lists_c/lab_part_
for p in $S/lists_c/lab_part_0*; do loop $p $S/labels_c labels $PY $S/label_codon_agreement.py & pids+=($!); done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d7c_c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c_c/$n.json" "$d" > "$S/d7c_c/$n.log" 2>&1 || r=1
  done < $S/lists_c/all.txt; exit $r ) & pids+=($!)
timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $S/slot_structure_k1c.json $(cat $S/lists_c/all.txt) > $S/slot_structure_k1c.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S/summarize_k1c.py > $S/summarize_k1c.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_k1c.tsv --only_runs $B/eval_runs.txt --delete || rc=1
mkdir -p $B/gstrat_c $B/d4d6_c $B/d7c_c $B/labels_c
cp $S/gstrat_c/*.json $B/gstrat_c/ 2>/dev/null; cp $S/d4d6_c/*.json $B/d4d6_c/ 2>/dev/null; cp $S/d7c_c/*.json $B/d7c_c/ 2>/dev/null; cp $S/labels_c/*.json $B/labels_c/ 2>/dev/null
cp $S/SUMMARY_C.md $S/summary_k1c.json $S/summarize_k1c.log $S/slot_structure_k1c.json $S/prune_manifest_k1c.tsv $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck_c.txt 2>&1 ); d=$?
echo "source digests (stageK1 pin; config/loss/train changed since by T1/T2 by design): $([ $d -eq 0 ] && echo unchanged || echo CHANGED)" | tee -a $S/source_digest_recheck_c.txt
( sha256sum -c --quiet $TD/stageT12/SOURCE_DIGESTS.txt > $S/source_digest_recheck_c_t12pin.txt 2>&1 ); d2=$?
echo "source digests (stageT12 pin = the tree these cells ran on): $([ $d2 -eq 0 ] && echo unchanged || echo CHANGED)" | tee -a $S/source_digest_recheck_c_t12pin.txt
[ $d2 -eq 0 ] || rc=1
cp $S/source_digest_recheck_c*.txt $B/
echo "post_k1c rc=$rc $(date '+%F %T')"; exit "$rc"
