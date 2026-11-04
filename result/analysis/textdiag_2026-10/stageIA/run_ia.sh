#!/usr/bin/env bash
# IA (2026-11-03; directive_independent_attention_20261103.txt): seed-42 from-scratch cells = the selected parents' exact commands + ia_entry.py
# --ia 1 + --routing_space clip_dense + --lambda_plan_distill 0 + --lambda_wasserstein 0 - top-p flags (stageIA/cmds, make_cmds.py), one idle GPU
# per cell through stageL/run_queue_main.sh (run dirs moved to the main result/, cell logs in the bundle); then the existing scorer chain on the
# pre-specified final epoch (COCO e044, NUS / Flickr e009) through ia_entry.py --ia 1 (+ postbio BIOG where the chain uses it), the view
# diagnostic on the IA finals, summarize_ia.py. No automatic 43 / 44, no grid. Exits with the failing status. No test, terminal or pin access.
#   run_ia.sh all
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageIA
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageIA_independent_attention_20261103; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out/viewdiag
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10IA_N44_s$2;; nus) echo td1_nus_V6fK64apG0PSIA_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PSIA_N9_s$2;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$(tag $1 $2)+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || return 1; echo "${M[0]}/epoch_ckpt/$(ep $1)"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
score() { local ds=$1 s=$2 k=$3 n d o W; n=$(grp $ds)_s$s; d=$(rdir $ds $s) || return 1; cfg $ds; o=$O/out/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $O/ia_entry.py --ia 1 --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    viewdiag) timeout 1800 nice -n 10 $ENVR $W $O/view_diag.py --result_dir $d --ids_json stageRA/rcp/out/${ds}_s$s.json --out $O/out/viewdiag/IA_${ds}_s$s.json > $O/out/viewdiag/IA_${ds}_s$s.log 2>&1;;
  esac; }
export -f tag ep grp rdir cfg score; export PY R C O ENVR
rc=0
case ${1:-} in
all)
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((12 * 1024 * 1024)) ] || { echo "disk guard: < 12 GB free (3 runs ~2.7 GB)"; exit 1; }
  mapfile -t G < <(freeg); [ ${#G[@]} -ge 3 ] || { echo "need 3 idle GPUs, found ${#G[@]}"; exit 1; }
  pids=(); i=0
  for ds in coco nus flickr25k; do bash $Q ${G[$i]} $B 5400 $O/cmds/$(tag $ds 42).cmd > $O/out/queue_$(tag $ds 42).log 2>&1 & pids+=($!); i=$((i + 1)); done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  nt=0; for ds in coco nus flickr25k; do d=$(rdir $ds 42) && [ -s $d/model_state_dict.pth ] && nt=$((nt + 1)); done
  echo "trained: $nt of 3"; [ $nt -eq 3 ] || { echo "run_ia all rc=1 $(date '+%F %T')"; exit 1; }
  nr=0; for ds in coco nus flickr25k; do grep -q "^\[ia\] ia=1; reader calls [1-9]" $B/$(tag $ds 42).log && nr=$((nr + 1)); done
  echo "cell logs with reader calls > 0: $nr of 3"; [ "$nr" -eq 3 ] || rc=1
  for f in $R/*IA_N*_s42+bs*/model_state_dict_best.pth; do [ -f "$f" ] && { echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints.txt; rm -f "$f"; }; done
  J=$O/jobs_42.txt; : > $J
  for ds in coco nus flickr25k; do for k in mideval decoding near collision viewdiag; do echo "$ds 42 $k" >> $J; done; done
  xargs -P 15 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
  for k in mideval decoding near collision; do n=0; for ds in coco nus flickr25k; do [ -s $O/out/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; echo "scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done
  n=$(ls $O/out/viewdiag/IA_*_s42.json 2>/dev/null | wc -l); echo "view diagnostic IA: $n of 3"; [ $n -eq 3 ] || rc=1
  bad=$(for ds in coco nus flickr25k; do for k in mideval decoding near collision; do f=$O/out/$k/$(grp $ds)_s42.log; grep -q "^\[ia\] ia=1; reader calls [1-9]" $f || echo $f; done; done | wc -l)
  echo "scorer logs without reader calls: $bad"; [ "$bad" -eq 0 ] || rc=1
  env -u PYTHONPATH $PY $O/summarize_ia.py --seeds 42 || rc=1;;
*) echo "usage: run_ia.sh all"; exit 2;;
esac
echo "run_ia $1 rc=$rc $(date '+%F %T')"; exit "$rc"
