#!/usr/bin/env bash
# Addendum P15B: P4 (label nMI) and P5 (permutation matrix) on the global-first DNA; P1-P3 are read from existing BIOG gstrat outputs. CPU.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/p15b; mkdir -p $O
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
ep() { awk -v ds=$1 -v a=$2 -v s=$3 '$1==ds && $2==a && $3==s {print $4}' $4 | sort -u | head -1; }
pids=()
for spec in "coco V6c1fK64apG0PS_N44 S2cK64G0OFF_N44 44" "nus V6fK64apG0PS_N9 S2cK64G0OFF_N9 9" "flickr25k V6fK64apG0PS_N9 S2condK64G0OFF_N9 9"; do set -- $spec
  RS=""; for s in 42 43 44; do d=$(ep $1 $2 $s $B/eval_runs.txt); RS="$RS $d/epoch_ckpt/$(printf e%03d $4)"; done
  for s in 42 43 44; do d=$(ep $1 $3 $s $BPD/eval_runs.txt); RS="$RS $d/epoch_ckpt/$(printf e%03d $4)"; done
  [ -s $O/labelnmi_$1.json ] || ( timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/diag6/label_code_nmi.py --dataset $1 --runs $RS --out $O/labelnmi_$1.json > $O/labelnmi_$1.log 2>&1 ) & pids+=($!)
done
for spec in "coco V6c1fK64apG0PSP_N44 44 v6o mscoco_clip_tokens_s1_v6c1f captions_axes_v6r3a.jsonl" "nus V6fK64apG0PSP_N9 9 v6c nuswide_clip_tokens_s1_v6f captions_axes_v6r1.jsonl" "flickr25k V6fK64apG0PSP_N4 4 v6c flickr25k_clip_tokens_s1_v6f captions_axes_v6r1.jsonl"; do set -- $spec
  EXTRA=""; [ $1 = flickr25k ] && EXTRA="--extra_rows_from_caption_file"
  for s in 42 43 44; do d=$(ep $1 $2 $s $B/eval_runs.txt)/epoch_ckpt/$(printf e%03d $3); n=$1_$2_s$s
    [ -s $O/matrix_$n.json ] || ( timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/slot_axis_matrix.py --slot2 $4 --boot 200 --oracle_mix 0.0 1.0 \
      --caption_file $C/$5/$6 --reference_text_cache $C/$5 $EXTRA --result_dir $d --out $O/matrix_$n.json > $O/matrix_$n.log 2>&1 ) & pids+=($!)
  done; done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
nl=$(ls $O/labelnmi_*.json 2>/dev/null | wc -l); nm=$(ls $O/matrix_*.json 2>/dev/null | wc -l); nf=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/*.log | wc -l)
echo "label nMI $nl of 3; matrices $nm of 9; logs where BIOG never fired: $nf"; [ $nl -eq 3 ] && [ $nm -eq 9 ] && [ $nf -eq 0 ] || rc=1; exit $rc
