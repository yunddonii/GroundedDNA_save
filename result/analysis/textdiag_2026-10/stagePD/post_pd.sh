#!/usr/bin/env bash
# Stage PD post-processing (rules: stagePD/PREREGISTRATION.md). Bounded waits for the pd_q* queues; then on the 6 arm runs, the
# 3 S2c N39 base runs and the 3 S2cK1d0 N39 reference runs (all re-scored on this tree): checkpoint guard (every arm holds the
# 5 free_router.* tensors), A3 v2 S2 axes with stratified readings -> gstrat, person split -> person_split, d4d6 -> d4d6,
# labels -> labels, D7c -> d7c, slot structure; summarize_pd.py; prune best copies; bundle; digest check vs the stagePD pin.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
K1B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
nq=$(cat $S/n_queues.txt)
for q in $(seq 0 $((nq - 1))); do
  until grep -q '^rc=' "$RUNS/pd_q$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 72000 ]; then echo "TIMEOUT waiting for pd_q$q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/pd_q$q.status" 2>/dev/null || { echo "pd_q$q rc != 0"; rc=1; }
done
mkdir -p $S/gstrat $S/person_split $S/d4d6 $S/d7c $S/labels $S/lists
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$1=="coco" && $2 ~ /^S2cPD[12]_N39$/ {print $4}' $B/eval_runs.txt > $S/lists/arms.txt
{ cat $S/lists/arms.txt; awk '$1=="coco" && $2=="S2c_N39" {print $4}' $S2B/eval_runs.txt; awk '$1=="coco" && $2=="S2cK1d0_N39" {print $4}' $K1B/eval_runs.txt; } > $S/lists/all.txt
echo "arm runs $(wc -l < $S/lists/arms.txt), runs to score $(wc -l < $S/lists/all.txt)"
[ "$(wc -l < $S/lists/arms.txt)" -eq 6 ] || rc=1
$ENVR $PY - $S/lists/arms.txt <<'PYEOF' > $S/checkpoint_guard.txt 2>&1 || rc=1
import os, sys, torch
bad = 0
for d in open(sys.argv[1]).read().split():
    sd = torch.load(os.path.join(d, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    k = sorted(x for x in sd if x.startswith("free_router."))
    ok = k == ["free_router.norm.bias", "free_router.norm.weight", "free_router.queries", "free_router.w_k", "free_router.w_v"]
    bad += not ok; print("OK " if ok else "BAD", os.path.basename(d), k)
sys.exit(1 if bad else 0)
PYEOF
cat $S/checkpoint_guard.txt
loop() { local list=$1 out=$2 tag=$3 suf=$4; shift 4; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d")$suf; [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
CAP="--caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap"
pids=(); split -n l/2 -d $S/lists/all.txt $S/lists/part_
for p in $S/lists/part_0*; do
  loop $p $S/gstrat gstrat "" $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 $CAP & pids+=($!)
  ( loop $p $S/person_split np _noperson $PY $S/a3_person_split.py --mode noperson --boot 300 $CAP; r1=$?
    loop $p $S/person_split po _personly $PY $S/a3_person_split.py --mode personly --boot 300 $CAP; r2=$?; exit $(( r1 | r2 )) ) & pids+=($!)
  loop $p $S/d4d6 d4d6 "" $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!)
  loop $p $S/labels labels "" $PY $TD/stageK1/label_codon_agreement.py & pids+=($!)
done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$S/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$S/d7c/$n.json" "$d" > "$S/d7c/$n.log" 2>&1 || r=1
  done < $S/lists/all.txt; exit $r ) & pids+=($!)
timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $S/slot_structure_pd.json $(cat $S/lists/all.txt) > $S/slot_structure_pd.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S/summarize_pd.py > $S/summarize_pd.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_pd.tsv --only_runs $B/eval_runs.txt --delete || rc=1
for x in gstrat person_split d4d6 d7c labels; do mkdir -p $B/$x; cp $S/$x/*.json $B/$x/ 2>/dev/null; done
cp $S/SUMMARY.md $S/summary_pd.json $S/summarize_pd.log $S/slot_structure_pd.json $S/checkpoint_guard.txt $S/prune_manifest_pd.tsv \
   $S/*.py $S/*.sh $S/PREREGISTRATION.md $S/suite_summary.txt $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS.txt > $S/source_digest_recheck.txt 2>&1 ); d=$?
echo "source digests unchanged since the stagePD pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck.txt $B/
echo "post_pd rc=$rc $(date '+%F %T')"
exit "$rc"
