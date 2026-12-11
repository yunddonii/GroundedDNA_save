#!/usr/bin/env bash
# Stage PD addendum N post: wait for the 6 pdn_q* permutation cells and the part-A decoding (pdn_dec2); slot x axis matrix + slot structure
# for every epoch checkpoint of the permuted runs; reference matrices on the unpermuted K64apG0 finals (COCO N44 e044, NUS N9 e009);
# decoding of the permuted finals; count checks; summarize_pd_n.py; bundle; digests.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/n
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_n.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
for q in $(seq 0 5); do
  until grep -q '^rc=' "$RUNS/pdn_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 72000 ] && { echo "TIMEOUT pdn_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdn_q$q.status" 2>/dev/null || { echo "pdn_q$q rc != 0"; rc=1; }
done
until grep -q '^rc=' "$RUNS/pdn_dec2.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 72000 ] && { echo "TIMEOUT pdn_dec2"; rc=1; break; }; sleep 60; done
grep -q '^rc=0' "$RUNS/pdn_dec2.status" 2>/dev/null || { echo "part-A decoding rc != 0"; rc=1; }
mkdir -p $O/matrix $O/slot $O/decoding $O/lists
awk '$2 ~ /^S2cK64apG0P_N(44|9)$/ {print $1, $4}' $B/eval_runs.txt > $O/lists/perm_runs.txt
echo "permuted runs: $(wc -l < $O/lists/perm_runs.txt)"; [ "$(wc -l < $O/lists/perm_runs.txt)" -eq 6 ] || rc=1
: > $O/lists/mat_dirs.txt
while read -r ds rd; do for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do [ -d "$e" ] && echo "$ds $e" >> $O/lists/mat_dirs.txt; done; done < $O/lists/perm_runs.txt
awk '$1 == "coco" && $2 == "S2cK64apG0_N44" {print $1, $4"/epoch_ckpt/e044"}' $B/eval_runs.txt >> $O/lists/mat_dirs.txt
awk '$1 == "nus" && $2 == "S2cK64apG0_N9" {print $1, $4"/epoch_ckpt/e009"}' $B/eval_runs.txt >> $O/lists/mat_dirs.txt
echo "matrix directories: $(wc -l < $O/lists/mat_dirs.txt)"
name() { local d=$1; echo "$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"; }
mat_one() { local ds=$1 d=$2 n; n=$(name "$d"); local rds; rds=$( [ $ds = coco ] && echo mscoco || echo nuswide ); local r=0
  local CAP="--caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap"
  [ -s $O/matrix/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir "$d" --out $O/matrix/$n.json > $O/matrix/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  [ $r -eq 0 ] || echo "scoring failed: $n"; return $r; }
export -f mat_one name; export O TD S PY ENVR C
rm -f $O/lists/mpart_*; split -n r/8 -d $O/lists/mat_dirs.txt $O/lists/mpart_
pids=(); for p in $O/lists/mpart_*; do ( r=0; while read -r ds d; do mat_one $ds "$d" || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
nd=$(wc -l < $O/lists/mat_dirs.txt); nm=$(ls $O/matrix/*.json 2>/dev/null | wc -l); echo "scored matrix $nm of $nd directories"; [ "$nm" -eq "$nd" ] || rc=1
# decoding of the permuted finals (part A tool; does the readable axis follow the permutation?)
while read -r ds rd; do e=$( [ $ds = coco ] && echo e044 || echo e009 ); rds=$( [ $ds = coco ] && echo mscoco || echo nuswide )
  n="$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$e"
  [ -s $O/decoding/$n.json ] || timeout 3600 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --result_dir "$rd/epoch_ckpt/$e" --caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || { echo "decoding failed: $n"; rc=1; }
done < $O/lists/perm_runs.txt
nj=$(ls $O/decoding/*.json 2>/dev/null | wc -l); echo "decoding files: $nj (24 endpoint + 6 permuted expected)"; [ "$nj" -eq 30 ] || rc=1
$PY $S/summarize_pd_n.py > $S/summarize_pd_n.log 2>&1 || rc=1
for x in matrix slot decoding; do mkdir -p $B/n/$x; cp $O/$x/*.json $B/n/$x/ 2>/dev/null; done
cp $S/SUMMARY_N.md $S/summary_pd_n.json $S/summarize_pd_n.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null
$PY $TD/disk/prune_best_checkpoints.py --manifest $S/prune_manifest_pd_n.tsv --only_runs $B/eval_runs.txt --delete || rc=1
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt > $S/source_digest_recheck_n.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-8 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_n.txt
[ $d -eq 0 ] || rc=1; cp $S/source_digest_recheck_n.txt $B/
echo "post_pd_n rc=$rc $(date '+%F %T')"; exit "$rc"
