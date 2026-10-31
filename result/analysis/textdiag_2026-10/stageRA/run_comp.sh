#!/usr/bin/env bash
# Addendum COMP: composition records for the v6 base and matched OFF finals (3 datasets x 3 seeds), CPU pool; "N of 18".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
: > stageRA/comp/jobs.txt
for spec in "coco V6c1fK64apG0PS_N44 S2cK64G0OFF_N44 44" "nus V6fK64apG0PS_N9 S2cK64G0OFF_N9 9" "flickr25k V6fK64apG0PS_N9 S2condK64G0OFF_N9 9"; do set -- $spec
  for s in 42 43 44; do
    d=$(awk -v ds=$1 -v a=$2 -v s=$s '$1==ds && $2==a && $3==s {print $4}' $B/eval_runs.txt | sort -u | head -1); echo "$1 base $s $d/epoch_ckpt/$(printf e%03d $4)" >> stageRA/comp/jobs.txt
    d=$(awk -v ds=$1 -v a=$3 -v s=$s '$1==ds && $2==a && $3==s {print $4}' $BPD/eval_runs.txt | sort -u | head -1); echo "$1 off $s $d/epoch_ckpt/$(printf e%03d $4)" >> stageRA/comp/jobs.txt
  done; done
one() { local ds=$1 m=$2 s=$3 d=$4 CAPF F; case $ds in coco) CAPF=$C/mscoco_clip_tokens_s1_v6c1f/captions_axes_v6r3a.jsonl; F=C_other_object;;
  nus) CAPF=$C/nuswide_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl; F=C_condition;; flickr25k) CAPF=$C/flickr25k_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl; F=C_condition;; esac
  [ -s stageRA/comp/${ds}_${m}_s$s.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/comp_eval.py --result_dir $d --caption_file $CAPF \
    --slot2_field $F --out stageRA/comp/${ds}_${m}_s$s.json > stageRA/comp/${ds}_${m}_s$s.log 2>&1; }
export -f one; export PY C
xargs -P 6 -L 1 bash -c 'one "$0" "$1" "$2" "$3"' < stageRA/comp/jobs.txt; rc=$?
n=$(ls stageRA/comp/*_{base,off}_s4[234].json 2>/dev/null | wc -l); echo "scored $n of 18"; [ "$n" -eq 18 ] || rc=1; exit $rc
