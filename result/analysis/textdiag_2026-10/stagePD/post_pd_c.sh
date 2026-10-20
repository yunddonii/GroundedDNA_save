#!/usr/bin/env bash
# Stage PD addendum C post-processing. Bounded waits for the pdc_q* queues; then on this tree (pin SOURCE_DIGESTS_amend4.txt):
# PD1m COCO N39/N44 (6), S2c N39/N44 (6), PD1 N39/N44 (6) -> eval-column + checkpoint guard, A3 v2 S2 axes + stratified readings,
# person split, d4d6, labels, D7c, slot structure, mask diagnostic (PD1m and PD1); summarize_pd_c.py; prune; bundle; digest check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/c; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_c.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
nq=$(cat $S/n_queues_c.txt)
for q in $(seq 0 $((nq - 1))); do
  until grep -q '^rc=' "$RUNS/pdc_q$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 72000 ]; then echo "TIMEOUT waiting for pdc_q$q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdc_q$q.status" 2>/dev/null || { echo "pdc_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/person_split $O/d4d6 $O/d7c $O/labels $O/mask_diag $O/lists
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
awk '$1=="coco" && $2 ~ /^S2cPD1m_N(39|44)$/ {print $4}' $B/eval_runs.txt > $O/lists/new_arms.txt
awk '$1=="coco" && $2 ~ /^S2cPD1_N(39|44)$/ {print $4}' $B/eval_runs.txt > $O/lists/pd1.txt
{ cat $O/lists/new_arms.txt $O/lists/pd1.txt; awk '$1=="coco" && $2 ~ /^S2c_N(39|44)$/ {print $4}' $S2B/eval_runs.txt; } > $O/lists/all.txt
echo "new arm runs $(wc -l < $O/lists/new_arms.txt); runs to score $(wc -l < $O/lists/all.txt)"
[ "$(wc -l < $O/lists/new_arms.txt)" -eq 6 ] || rc=1
$ENVR $PY - $O/lists/new_arms.txt <<'PYEOF' > $O/checkpoint_and_eval_guard.txt 2>&1 || rc=1
import csv, os, sys, torch
bad = 0
for d in open(sys.argv[1]).read().split():
    sd = torch.load(os.path.join(d, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    k = sorted(x for x in sd if x.startswith("free_router."))
    last = list(csv.DictReader(open(os.path.join(d, "log.csv"))))[-1]
    a = open(os.path.join(d, "args.txt")).read()
    ok = len(k) == 5 and last.get("eval_mAP_at_R", "") != "" and "postmask" in a
    bad += not ok; print("OK " if ok else "BAD", os.path.basename(d), len(k), last.get("eval_mAP_at_R"))
sys.exit(1 if bad else 0)
PYEOF
cat $O/checkpoint_and_eval_guard.txt
loop() { local list=$1 out=$2 tag=$3 suf=$4; shift 4; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d")$suf; [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
CAP="--caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap"
pids=(); split -n l/3 -d $O/lists/all.txt $O/lists/part_
for p in $O/lists/part_0*; do
  loop $p $O/gstrat gstrat "" $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 $CAP & pids+=($!)
  ( loop $p $O/person_split np _noperson $PY $S/a3_person_split.py --mode noperson --boot 300 $CAP; r1=$?
    loop $p $O/person_split po _personly $PY $S/a3_person_split.py --mode personly --boot 300 $CAP; r2=$?; exit $(( r1 | r2 )) ) & pids+=($!)
  loop $p $O/d4d6 d4d6 "" $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!)
  loop $p $O/labels labels "" $PY $TD/stageK1/label_codon_agreement.py & pids+=($!)
done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$O/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$O/d7c/$n.json" "$d" > "$O/d7c/$n.log" 2>&1 || r=1
  done < $O/lists/all.txt; exit $r ) & pids+=($!)
( r=0; cat $O/lists/new_arms.txt $O/lists/pd1.txt | while read -r d; do n=$(nm "$d"); [ -s "$O/mask_diag/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $S/mask_diag.py "$d" 500 2> "$O/mask_diag/$n.log" | tail -1 > "$O/mask_diag/$n.json" || r=1
  done; exit $r ) & pids+=($!)
timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot_structure_c.json $(cat $O/lists/all.txt) > $O/slot_structure_c.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S/summarize_pd_c.py > $S/summarize_pd_c.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_pd_c.tsv --only_runs $B/eval_runs.txt --delete || rc=1
for x in gstrat person_split d4d6 d7c labels mask_diag; do mkdir -p $B/c/$x; cp $O/$x/*.json $B/c/$x/ 2>/dev/null; done
cp $O/slot_structure_c.json $O/checkpoint_and_eval_guard.txt $B/c/ 2>/dev/null
cp $S/SUMMARY_C.md $S/summary_pd_c.json $S/summarize_pd_c.log $S/prune_manifest_pd_c.tsv $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend4.txt > $S/source_digest_recheck_c.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-4 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_c.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck_c.txt $B/
echo "post_pd_c rc=$rc $(date '+%F %T')"
exit "$rc"
