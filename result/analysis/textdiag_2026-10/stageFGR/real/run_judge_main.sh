#!/usr/bin/env bash
# (2026-12-01) blind judge of run1/judge_tasks.jsonl: 6 shards on GPUs 0-5 in parallel, then annotations. Exit = failed shards.
set -u
H=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFGR/real; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=$H/run1
pids=(); for s in 0 1 2 3 4 5; do
  env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$s HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 7200 $PY -I $H/vlm_judge.py $R/judge_tasks.jsonl $R/answers_s$s.jsonl $s 6 > $R/judge_s$s.log 2>&1 &
  pids+=($!); done
fail=0; for i in 0 1 2 3 4 5; do wait ${pids[$i]}; rc=$?; echo "shard $i rc=$rc $(date '+%T')"; [ $rc -eq 0 ] || fail=$((fail+1)); done
[ $fail -eq 0 ] || exit $fail
$PY -I $H/make_annotations.py $H/spec_real_coco_20261201.json $R/topk.json $(ls $R/answers_s*.jsonl | paste -sd,) $R/annotations.jsonl || exit 20
$PY -I $H/../score_detail_retrieval.py --manifest $H/manifest_real_coco_20261201.json --annotations $R/annotations.jsonl --out $R/SCORE_vs_OFF_s42.json --baseline OFF_s42 || exit 21
echo "done $(date '+%T')"
