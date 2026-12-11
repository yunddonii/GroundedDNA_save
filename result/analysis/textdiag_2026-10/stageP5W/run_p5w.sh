#!/usr/bin/env bash
# P5W (2026-11-03; decision_rgs8_completed_p5w_20261103.txt section 3): P5 axis-permutation control on the SELECTED recipe.
# 6 validation cells from scratch: COCO T10W15 N44 and Flickr base N9, seeds 42-44 = the parents' exact commands + new tag + the existing
# --text_slot_permutation 1,2,3,0 (one idle GPU per cell through stageL/run_queue_main.sh; run dirs moved to the main result/). Then
# stagePD/slot_axis_matrix.py under stageRA/postbio_score.py --mode BIOG (the P15B arguments, canonical reference axes) on the 6 permuted
# finals AND the 6 selected parents (exact tag / epoch / seed selectors; one matching run dir required). NUS N9 P5 is reused from P15B.
# summarize_p5w.py -> stageRA/SUMMARY_P5W.md. Exits with the failing status. No test, terminal or pin access.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageP5W
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageP5W_permutation_20261103; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "selector $1: ${#M[@]} run dirs" >&2; return 1; }; echo "${M[0]}/epoch_ckpt/$2"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
matrix() { local tag=$1 ep=$2 ds=$3 d n EXTRA=""; n=$tag; d=$(rdir $tag $ep) || return 1; [ -s $O/out/matrix_$n.json ] && return 0
  case $ds in coco) S2=v6o; CF=mscoco_clip_tokens_s1_v6c1f; CP=captions_axes_v6r3a.jsonl;; flickr25k) S2=v6c; CF=flickr25k_clip_tokens_s1_v6f; CP=captions_axes_v6r1.jsonl; EXTRA="--extra_rows_from_caption_file";; esac
  timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/slot_axis_matrix.py --slot2 $S2 --boot 200 --oracle_mix 0.0 1.0 \
    --caption_file $C/$CF/$CP --reference_text_cache $C/$CF $EXTRA --result_dir $d --out $O/out/matrix_$n.json > $O/out/matrix_$n.log 2>&1; }
export -f rdir matrix; export PY R C O ENVR
rc=0
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((20 * 1024 * 1024)) ] || { echo "disk guard: < 20 GB free"; exit 1; }
mapfile -t G < <(freeg); [ ${#G[@]} -ge 6 ] || { echo "6 idle GPUs needed, found ${#G[@]}"; exit 1; }
pids=(); i=0
for t in td1_coco_V6c1fK64apG0PSLT10W15P_N44 td1_flickr_V6fK64apG0PSP_N9; do for s in 42 43 44; do
  bash $Q ${G[$i]} $B 5400 $O/cmds/${t}_s$s.cmd > $O/out/queue_${t}_s$s.log 2>&1 & pids+=($!); i=$((i + 1)); done; done
for p in "${pids[@]}"; do wait $p || rc=1; done
nt=0; for t in "td1_coco_V6c1fK64apG0PSLT10W15P_N44 e044" "td1_flickr_V6fK64apG0PSP_N9 e009"; do set -- $t; for s in 42 43 44; do d=$(rdir ${1}_s$s $2) && [ -s $d/model_state_dict.pth ] && nt=$((nt + 1)); done; done
echo "trained: $nt of 6"; [ $nt -eq 6 ] || { echo "run_p5w rc=1 $(date '+%F %T')"; exit 1; }
for f in $R/*T10W15P_N44_s4[234]+bs*/model_state_dict_best.pth $R/*V6fK64apG0PSP_N9_s4[234]+bs*/model_state_dict_best.pth; do [ -f "$f" ] && { echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints_p5w.txt; rm -f "$f"; }; done
J=$O/jobs.txt; : > $J
for s in 42 43 44; do echo "td1_coco_V6c1fK64apG0PSLT10W15P_N44_s$s e044 coco" >> $J; echo "td1_coco_V6c1fK64apG0PSLT10W15_N44_s$s e044 coco" >> $J
  echo "td1_flickr_V6fK64apG0PSP_N9_s$s e009 flickr25k" >> $J; echo "td1_flickr_V6fK64apG0PS_N9_s$s e009 flickr25k" >> $J; done
xargs -P 12 -L 1 bash -c 'matrix "$0" "$1" "$2"' < $J || rc=1
nm=$(ls $O/out/matrix_*.json 2>/dev/null | wc -l); echo "matrices: $nm of 12"; [ $nm -eq 12 ] || rc=1
nf=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/out/matrix_*.log | wc -l); echo "matrix logs where BIOG never fired: $nf"; [ $nf -eq 0 ] || rc=1
env -u PYTHONPATH $PY $O/summarize_p5w.py || rc=1
echo "run_p5w rc=$rc $(date '+%F %T')"; exit "$rc"
