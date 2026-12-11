#!/usr/bin/env bash
# Score the Stage-1 COCO text-OFF runs (N39, K128, gate on, --disable_text_supervision) with the SAME S2-axis stratified scorer
# as the PD arms (reference only: the recipe differs from K64apG0). CPU, 3 in parallel, bounded.
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; O=$TD/stagePD/offref; P=$TD/precheck; C=/home/yschoi/gdna_cache_dense
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
CAP="--caption_file $C/mscoco_clip_tokens_s1_s2cap/captions_s2v3.jsonl --reference_text_cache $C/mscoco_clip_tokens_s1_s2cap"
rc=0; pids=()
for s in 42 43 44; do
  d=$(ls -d /home/yschoi/GroundedDNA/result/*_td1_coco_OFF_s${s}+* | head -1)
  ( timeout 2400 nice -n 10 $ENVR $PY $P/global_stratified.py --axes s2 --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir "$d" --out $O/gstrat_OFF_s$s.json > $O/gstrat_OFF_s$s.log 2>&1 ) & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "offref rc=$rc"; exit "$rc"
