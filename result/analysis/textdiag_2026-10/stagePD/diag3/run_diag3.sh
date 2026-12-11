#!/usr/bin/env bash
# seed stability of image-similarity -> code-similarity, 5 arms on GPUs 0-4 (inference only), bounded.
cd /home/yschoi/gdna_textdiag || exit 90
S=result/analysis/textdiag_2026-10/stagePD; D=$S/diag3; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
rc=0; pids=(); g=0
for spec in "coco S2cK64apG0_N44" "coco S2cK64G0OFF_N44" "coco S2cK64ap_N44" "nus S2cK64apG0_N9" "nus S2cK64G0OFF_N9"; do
  set -- $spec; ds=$1; arm=$2
  runs=$(awk -v d=$ds -v a=$arm '$1==d && $2==a {print $3, $4}' $B/eval_runs.txt | sort -n | awk '{print $2}' | tr '\n' ' ')
  ( timeout 3600 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$g GDNA_NUM_SEMANTIC_PARTS=5 $PY $S/seed_stability.py --runs $runs --label "$ds $arm" --out $D/stab_${ds}_${arm}.json > $D/stab_${ds}_${arm}.log 2>&1 ) & pids+=($!)
  g=$((g+1))
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "diag3 rc=$rc"; exit "$rc"
