#!/usr/bin/env bash
# Stage PD addenda A/B post-processing. Bounded waits for the pdb_q* queues; then, on this tree (pin SOURCE_DIGESTS_amend3.txt):
# the 15 new arm runs, the 12 S2c bases at the stability lengths, and the COCO N39 references (S2c, PD1, K1d0) -> eval-column
# check, checkpoint guard, A3 v2 S2 axes + stratified readings (b/gstrat), person split (b/person_split), d4d6 (b/d4d6),
# labels (b/labels), D7c on COCO (b/d7c), slot structure; summarize_pd_b.py; prune best copies; bundle; digest check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/b; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
K1B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_b.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
nq=$(cat $S/n_queues_b.txt)
for q in $(seq 0 $((nq - 1))); do
  until grep -q '^rc=' "$RUNS/pdb_q$q.status" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -gt 72000 ]; then echo "TIMEOUT waiting for pdb_q$q"; rc=1; break; fi; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdb_q$q.status" 2>/dev/null || { echo "pdb_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/person_split $O/d4d6 $O/d7c $O/labels $O/lists
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
for ds in coco nus flickr25k; do
  { awk -v d=$ds '$1==d && ($2 ~ /^S2cPD1_N(44|4|9)$/ || $2=="S2cPDK_N39") {print $4}' $B/eval_runs.txt
    awk -v d=$ds '$1==d && (($2=="S2c_N44" && d=="coco") || ($2 ~ /^S2c_N(4|9)$/ && d=="nus") || ($2=="S2c_N4" && d=="flickr25k") || ($2=="S2c_N39" && d=="coco")) {print $4}' $S2B/eval_runs.txt
    [ $ds = coco ] && awk '$1=="coco" && $2=="S2cPD1_N39" {print $4}' $B/eval_runs.txt
    [ $ds = coco ] && awk '$1=="coco" && $2=="S2cK1d0_N39" {print $4}' $K1B/eval_runs.txt; } | sort -u > $O/lists/$ds.txt
done
cat $O/lists/coco.txt $O/lists/nus.txt $O/lists/flickr25k.txt > $O/lists/all.txt
awk '($2 ~ /^S2cPD1_N(44|4|9)$/ || $2=="S2cPDK_N39") {print $4}' $B/eval_runs.txt > $O/lists/new_arms.txt
echo "new arm runs $(wc -l < $O/lists/new_arms.txt); runs to score $(wc -l < $O/lists/all.txt) (coco $(wc -l < $O/lists/coco.txt), nus $(wc -l < $O/lists/nus.txt), flickr $(wc -l < $O/lists/flickr25k.txt))"
[ "$(wc -l < $O/lists/new_arms.txt)" -eq 15 ] || rc=1
$ENVR $PY - $O/lists/new_arms.txt <<'PYEOF' > $O/checkpoint_and_eval_guard.txt 2>&1 || rc=1
import csv, os, sys, torch
bad = 0
for d in open(sys.argv[1]).read().split():
    sd = torch.load(os.path.join(d, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    k = sorted(x for x in sd if x.startswith("free_router."))
    last = list(csv.DictReader(open(os.path.join(d, "log.csv"))))[-1]
    ok = len(k) == 5 and last.get("eval_mAP_at_R", "") != "" and last.get("eval_unique_code_ratio", "") != ""
    bad += not ok; print("OK " if ok else "BAD", os.path.basename(d), len(k), last.get("eval_mAP_at_R"))
sys.exit(1 if bad else 0)
PYEOF
cat $O/checkpoint_and_eval_guard.txt
loop() { local list=$1 out=$2 tag=$3 suf=$4; shift 4; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d")$suf; [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
ref() { case $1 in coco) echo mscoco;; nus) echo nuswide;; flickr25k) echo flickr25k;; esac; }
pids=()
for ds in coco nus flickr25k; do rds=$(ref $ds); CAP="--caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap"
  extra=""; [ $ds = flickr25k ] && extra="--extra_rows_from_caption_file"
  split -n l/2 -d $O/lists/$ds.txt $O/lists/${ds}_part_
  for p in $O/lists/${ds}_part_0*; do
    loop $p $O/gstrat gstrat "" $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 $CAP $extra & pids+=($!)
    ( loop $p $O/person_split np _noperson $PY $S/a3_person_split.py --mode noperson --boot 300 $CAP $extra; r1=$?
      loop $p $O/person_split po _personly $PY $S/a3_person_split.py --mode personly --boot 300 $CAP $extra; r2=$?; exit $(( r1 | r2 )) ) & pids+=($!)
  done
done
split -n l/3 -d $O/lists/all.txt $O/lists/d4_part_
for p in $O/lists/d4_part_0*; do loop $p $O/d4d6 d4d6 "" $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!); done
split -n l/2 -d $O/lists/all.txt $O/lists/lab_part_
for p in $O/lists/lab_part_0*; do loop $p $O/labels labels "" $PY $TD/stageK1/label_codon_agreement.py & pids+=($!); done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$O/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$O/d7c/$n.json" "$d" > "$O/d7c/$n.log" 2>&1 || r=1
  done < $O/lists/coco.txt; exit $r ) & pids+=($!)
split -n l/2 -d $O/lists/all.txt $O/lists/ss_part_
for p in $O/lists/ss_part_0*; do timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $p.json $(cat $p) > $p.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY -c "import glob, json; R = {}
for p in sorted(glob.glob('$O/lists/ss_part_0*.json')): R.update(json.load(open(p)))
json.dump(R, open('$O/slot_structure_b.json', 'w'), indent=1); print(len(R), 'runs in slot structure')" || rc=1
$PY $S/summarize_pd_b.py > $S/summarize_pd_b.log 2>&1 || rc=1
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_pd_b.tsv --only_runs $B/eval_runs.txt --delete || rc=1
for x in gstrat person_split d4d6 d7c labels; do mkdir -p $B/b/$x; cp $O/$x/*.json $B/b/$x/ 2>/dev/null; done
cp $O/slot_structure_b.json $O/checkpoint_and_eval_guard.txt $B/b/ 2>/dev/null
cp $S/SUMMARY_B.md $S/summary_pd_b.json $S/summarize_pd_b.log $S/prune_manifest_pd_b.tsv $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend3.txt > $S/source_digest_recheck_b.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-3 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_b.txt
[ $d -eq 0 ] || rc=1
cp $S/source_digest_recheck_b.txt $B/
echo "post_pd_b rc=$rc $(date '+%F %T')"
exit "$rc"
