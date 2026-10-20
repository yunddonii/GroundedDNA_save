#!/usr/bin/env bash
# Stage PD addendum H post-processing: wait for the 3 offline-student queues; score the 24 offline students and the references
# (S2c N44/N9 and PD1 N44/N9) into stagePD/d/ on the amendment-5 tree; retrieval of the offline students by offline_mideval;
# summarize_pd_h.py; bundle; digest check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/h; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
S2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_h.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
for q in 0 1 2; do
  until grep -q '^rc=' "$RUNS/pdh_off_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 36000 ] && { echo "TIMEOUT pdh_off_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdh_off_q$q.status" 2>/dev/null || { echo "pdh_off_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/person_split $O/d4d6 $O/d7c $O/labels $O/mask_diag $O/mideval $O/lists
for x in gstrat person_split d4d6 d7c labels mask_diag mideval; do cp -n $S/d/$x/*.json $O/$x/ 2>/dev/null; done   # reuse the D scores of the references
nm() { basename "$1" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//'; }
for ds in coco nus; do
  { awk -v d=$ds '$1==d {print $4}' $B/offline_runs_h.txt
    awk -v d=$ds '$1==d && $2 ~ /^S2cOSPoff_/ {print $4}' $B/offline_runs.txt
    awk -v d=$ds '$1==d && (($2=="S2c_N44" && d=="coco") || ($2=="S2c_N9" && d=="nus")) {print $4}' $S2B/eval_runs.txt
    awk -v d=$ds '$1==d && (($2=="S2cPD1_N44" && d=="coco") || ($2=="S2cPD1_N9" && d=="nus")) {print $4}' $B/eval_runs.txt; } | sort -u > $O/lists/$ds.txt
done
awk '{print $4}' $B/offline_runs_h.txt | sort -u > $O/lists/offline.txt
cat $O/lists/coco.txt $O/lists/nus.txt > $O/lists/all.txt
echo "offline students $(wc -l < $O/lists/offline.txt); runs to score $(wc -l < $O/lists/all.txt)"
[ "$(wc -l < $O/lists/offline.txt)" -eq 12 ] || rc=1
loop() { local list=$1 out=$2 tag=$3 suf=$4; shift 4; local r=0
  while read -r d; do [ -z "$d" ] && continue; n=$(nm "$d")$suf; [ -s "$out/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR "$@" --result_dir "$d" --out "$out/$n.json" > "$out/$n.$tag.log" 2>&1 || { echo "$tag $n failed"; r=1; }
  done < "$list"; return $r; }
ref() { case $1 in coco) echo mscoco;; nus) echo nuswide;; esac; }
pids=()
for ds in coco nus; do rds=$(ref $ds); CAP="--caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap"
  split -n l/3 -d $O/lists/$ds.txt $O/lists/${ds}_part_
  for p in $O/lists/${ds}_part_0*; do
    loop $p $O/gstrat gstrat "" $PY $P/global_stratified.py --axes s2 --boot 300 --oracle_mix 0.0 1.0 $CAP & pids+=($!)
    ( loop $p $O/person_split np _noperson $PY $S/a3_person_split.py --mode noperson --boot 300 $CAP; r1=$?
      loop $p $O/person_split po _personly $PY $S/a3_person_split.py --mode personly --boot 300 $CAP; r2=$?; exit $(( r1 | r2 )) ) & pids+=($!)
  done
done
split -n l/3 -d $O/lists/all.txt $O/lists/d4_part_
for p in $O/lists/d4_part_0*; do loop $p $O/d4d6 d4d6 "" $PY $TD/stageS2/d4d6_s2.py --boot 1000 & pids+=($!); loop $p $O/labels labels "" $PY $TD/stageK1/label_codon_agreement.py & pids+=($!); done
( r=0; while read -r d; do n=$(nm "$d"); [ -s "$O/d7c/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out "$O/d7c/$n.json" "$d" > "$O/d7c/$n.log" 2>&1 || r=1
  done < $O/lists/coco.txt; exit $r ) & pids+=($!)
( r=0; grep -v "S2c_N" $O/lists/all.txt | while read -r d; do n=$(nm "$d"); [ -s "$O/mask_diag/$n.json" ] && continue
    timeout 1800 nice -n 10 $ENVR $PY $S/mask_diag.py "$d" 500 2> "$O/mask_diag/$n.log" | tail -1 > "$O/mask_diag/$n.json" || r=1
  done; exit $r ) & pids+=($!)
loop $O/lists/offline.txt $O/mideval mideval "" $PY $S/offline_mideval.py & pids+=($!)
timeout 3600 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot_structure_h.json $(cat $O/lists/all.txt) > $O/slot_structure_h.log 2>&1 & pids+=($!)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
$PY $S/summarize_pd_h.py > $S/summarize_pd_h.log 2>&1 || rc=1
for x in gstrat person_split d4d6 d7c labels mask_diag mideval; do mkdir -p $B/h/$x; cp $O/$x/*.json $B/h/$x/ 2>/dev/null; done
cp $O/slot_structure_h.json $B/h/ 2>/dev/null
cp $S/SUMMARY_H.md $S/summary_pd_h.json $S/summarize_pd_h.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend5.txt > $S/source_digest_recheck_h.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-5 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_h.txt
[ $d -eq 0 ] || rc=1; cp $S/source_digest_recheck_h.txt $B/
echo "post_pd_h rc=$rc $(date '+%F %T')"; exit "$rc"
