#!/usr/bin/env bash
# Stage PD addendum K post-processing: wait for the 12 pdk_q* queues; for every E run and every epoch checkpoint (epoch_ckpt/e<eee>)
# build a codebook-mean sibling (e<eee>_cb: same checkpoint hard-linked, sidecar copied, args.txt without the student flags), then
# score both: A3 v2 S2 axes + stratified readings, d4d6, labels, slot structure (one call per directory), D7c (COCO), mask diagnostic
# (student), offline_mideval (codebook-mean; the student's retrieval is the run's own mid-eval row). summarize_pd_k.py (+ codon map + codon stability readouts); bundle; digests.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/k; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_k.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
for q in $(seq 0 11); do
  until grep -q '^rc=' "$RUNS/pdk_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 72000 ] && { echo "TIMEOUT pdk_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdk_q$q.status" 2>/dev/null || { echo "pdk_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/d4d6 $O/labels $O/slot $O/d7c $O/mask_diag $O/mideval $O/lists $O/codonmap $O/stability
awk '$2 ~ /^S2cK64ap(G0|PS|TR|TRG0)_N44$/ {print $1, $4}' $B/eval_runs.txt > $O/lists/runs.txt
echo "K runs: $(wc -l < $O/lists/runs.txt)"; [ "$(wc -l < $O/lists/runs.txt)" -eq 12 ] || rc=1
: > $O/lists/dirs.txt
while read -r ds rd; do
  for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do
    [ -d "$e" ] || continue; cb="${e}_cb"
    if ! grep -qE '^free_router-*anchors$' "$e/args.txt"; then echo "$ds $e student" >> $O/lists/dirs.txt; continue; fi   # K64b: no student, one routing
    if [ ! -s "$cb/model_state_dict.pth" ]; then
      mkdir -p "$cb"; ln -f "$e/model_state_dict.pth" "$cb/model_state_dict.pth"; cp "$e/model_state_dict.pth.runtime.json" "$cb/"
      grep -v -E "^(free_router|lambda_plan_distill|plan_distill_target|free_router_freeze_epoch|lambda_anchor_distill)-" "$e/args.txt" > "$cb/args.txt"
    fi
    echo "$ds $e student" >> $O/lists/dirs.txt; echo "$ds $cb cbmean" >> $O/lists/dirs.txt
  done
done < $O/lists/runs.txt
echo "epoch directories to score: $(wc -l < $O/lists/dirs.txt)"
ref() { case $1 in coco) echo mscoco;; nus) echo nuswide;; flickr25k) echo flickr25k;; esac; }
name() { local d=$1; echo "$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"; }
score_one() {   # $1 ds, $2 dir, $3 routing
  local ds=$1 d=$2 rt=$3 n; n=$(name "$d"); local rds; rds=$(ref $ds); local r=0
  local CAP="--caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap"
  local extra=""; [ $ds = flickr25k ] && extra="--extra_rows_from_caption_file"
  [ -s $O/gstrat/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $P/global_stratified.py --axes s2 --boot 200 --oracle_mix 0.0 1.0 $CAP $extra --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ -s $O/d4d6/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS2/d4d6_s2.py --boot 500 --result_dir "$d" --out $O/d4d6/$n.json > $O/d4d6/$n.log 2>&1 || r=1
  [ -s $O/labels/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageK1/label_codon_agreement.py --result_dir "$d" --out $O/labels/$n.json > $O/labels/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  if [ $ds = coco ]; then [ -s $O/d7c/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out $O/d7c/$n.json "$d" > $O/d7c/$n.log 2>&1 || r=1; fi
  if [ $rt = student ]; then [ -s $O/mask_diag/$n.json ] || { timeout 1800 nice -n 10 $ENVR $PY $S/mask_diag.py "$d" 500 2> $O/mask_diag/$n.log | tail -1 > $O/mask_diag/$n.json || r=1; }
  else [ -s $O/mideval/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $S/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1; fi
  [ $r -eq 0 ] || echo "scoring failed: $n"; return $r; }
export -f score_one name ref; export O P TD S PY ENVR C
split -n r/12 -d $O/lists/dirs.txt $O/lists/dpart_
pids=(); for p in $O/lists/dpart_*; do ( r=0; while read -r ds d rt; do score_one $ds "$d" $rt || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
# completeness: every listed directory must have its scorer outputs (a part that never ran prints no error)
nd=$(wc -l < $O/lists/dirs.txt); ng=$(ls $O/gstrat/*.json 2>/dev/null | wc -l); echo "scored gstrat $ng of $nd directories"; [ "$ng" -eq "$nd" ] || rc=1
# codon map readout (final checkpoints, the 12 K runs; the K64ap comparator was read in addendum I/J) and codon stability (every
# epoch checkpoint; the 12 K runs + K64ap), CPU
awk '$1 == "coco" && $2 ~ /^S2cK64ap(G0|PS|TR|TRG0)_N44$/ {print $4}' $B/eval_runs.txt > $O/lists/codonmap_runs.txt
awk '$1 == "coco" && $2 ~ /^S2cK64ap(G0|PS|TR|TRG0)?_N44$/ {print $4}' $B/eval_runs.txt > $O/lists/stability_runs.txt
echo "codon map runs: $(wc -l < $O/lists/codonmap_runs.txt); stability runs: $(wc -l < $O/lists/stability_runs.txt)"
[ "$(wc -l < $O/lists/codonmap_runs.txt)" -eq 12 ] && [ "$(wc -l < $O/lists/stability_runs.txt)" -eq 15 ] || rc=1
while read -r rd; do n=$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')
  [ -s $O/codonmap/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $S/codon_map_readout.py --result_dir "$rd" --out $O/codonmap/$n.json > $O/codonmap/$n.log 2>&1 || { echo "codon map failed: $n"; rc=1; }
done < $O/lists/codonmap_runs.txt
while read -r rd; do n=$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')
  [ -s $O/stability/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $S/codon_stability.py --result_dir "$rd" --out $O/stability/$n.json > $O/stability/$n.log 2>&1 || { echo "stability failed: $n"; rc=1; }
done < $O/lists/stability_runs.txt
$PY $S/summarize_pd_k.py > $S/summarize_pd_k.log 2>&1 || rc=1
for x in gstrat d4d6 labels slot d7c mask_diag mideval codonmap stability; do mkdir -p $B/k/$x; cp $O/$x/*.json $B/k/$x/ 2>/dev/null; done
cp $S/SUMMARY_K.md $S/summary_pd_k.json $S/summarize_pd_k.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_pd_k.tsv --only_runs $B/eval_runs.txt --delete || rc=1
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend7.txt > $S/source_digest_recheck_k.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-7 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_k.txt
[ $d -eq 0 ] || rc=1; cp $S/source_digest_recheck_k.txt $B/
echo "post_pd_k rc=$rc $(date '+%F %T')"; exit "$rc"
