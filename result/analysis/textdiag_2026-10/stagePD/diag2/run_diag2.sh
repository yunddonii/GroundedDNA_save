#!/usr/bin/env bash
# secondary-axis diagnosis, CPU: (a) router mass on S2 primary/secondary targets (K64apG0 COCO N44 finals); (b) secondary axis re-scored on
# DIFF-only captions (COCO N44 K64apG0/OFF, NUS N9 K64apG0/OFF). Bounded.
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; D=$S/diag2; C=/home/yschoi/gdna_cache_dense; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
rc=0; pids=()
G0=$(awk '$1=="coco" && $2=="S2cK64apG0_N44" {print $4}' $B/eval_runs.txt | tr '\n' ' ')
for t in primary secondary; do
  ( timeout 5400 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $D/targets_$t.npz --out $D/routermass_$t.json $G0 > $D/routermass_$t.log 2>&1 ) & pids+=($!)
done
while read -r ds arm s rd; do
  e=$( [ $ds = coco ] && echo e044 || echo e009 ); rds=$( [ $ds = coco ] && echo mscoco || echo nuswide ); n="$(basename $rd | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$e"
  ( timeout 2400 $ENVR $PY $P/global_stratified.py --axes s2 --boot 200 --oracle_mix 0.0 1.0 --caption_file $D/captions_s2v3_${ds}_secondary_DIFF_only.jsonl \
      --reference_text_cache $C/${rds}_clip_tokens_s1_s2cap --result_dir "$rd/epoch_ckpt/$e" --out $D/diffonly_$n.json > $D/diffonly_$n.log 2>&1 ) & pids+=($!)
done < <(awk '($1=="coco" && ($2=="S2cK64apG0_N44" || $2=="S2cK64G0OFF_N44")) || ($1=="nus" && ($2=="S2cK64apG0_N9" || $2=="S2cK64G0OFF_N9"))' $B/eval_runs.txt)
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "diag2 rc=$rc"; exit "$rc"
