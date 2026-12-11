#!/usr/bin/env bash
# Addendum N, part A: codon -> word decoding of the endpoint checkpoints (deployed codes), CPU, 12 in parallel, bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; O=$S/n/decoding; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; C=/home/yschoi/gdna_cache_dense
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
: > $S/n/lists/dec_jobs.txt
awk '$2 ~ /^(S2cK64apG0|S2cK64G0OFF)_N44$/ && $1 == "coco" {print $1, $4, "e044"}' $B/eval_runs.txt >> $S/n/lists/dec_jobs.txt
awk '$2 == "S2cK64apG0_N39" && $1 == "coco" {print $1, $4, "e039"}' $B/eval_runs.txt >> $S/n/lists/dec_jobs.txt
awk '$2 == "S2cK64G0OFF_N44" && $1 == "coco" {print $1, $4, "e039"}' $B/eval_runs.txt >> $S/n/lists/dec_jobs.txt
awk '$2 ~ /^(S2cK64apG0|S2cK64G0OFF)_N9$/ && $1 == "nus" {print $1, $4, "e009"}' $B/eval_runs.txt >> $S/n/lists/dec_jobs.txt
awk '$2 ~ /^(S2cK64apG0|S2cK64G0OFF)_N14$/ && $1 == "nus" {print $1, $4, "e014"}' $B/eval_runs.txt >> $S/n/lists/dec_jobs.txt
n=$(wc -l < $S/n/lists/dec_jobs.txt); echo "decoding jobs: $n"; [ "$n" -eq 24 ] || { echo "expected 24 jobs"; exit 1; }
dec_one() { local ds=$1 rd=$2 e=$3; local rds; rds=$( [ $ds = coco ] && echo mscoco || echo nuswide )
  local nm; nm="$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$e"
  [ -s $O/$nm.json ] && return 0
  timeout 3600 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --result_dir "$rd/epoch_ckpt/$e" --caption_file $C/${rds}_clip_tokens_s1_s2cap/captions_s2v3.jsonl --out $O/$nm.json > $O/$nm.log 2>&1 || { echo "decoding failed: $nm"; return 1; }; }
export -f dec_one; export O S PY C ENVR
rm -f $S/n/lists/dec_part_*; split -n r/12 -d $S/n/lists/dec_jobs.txt $S/n/lists/dec_part_
rc=0; pids=(); for p in $S/n/lists/dec_part_*; do ( r=0; while read -r ds rd e; do dec_one $ds "$rd" $e || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
nj=$(ls $O/*.json 2>/dev/null | wc -l); echo "decoded $nj of $n"; [ "$nj" -ge "$n" ] || rc=1
echo "run_dec_n rc=$rc"; exit "$rc"
