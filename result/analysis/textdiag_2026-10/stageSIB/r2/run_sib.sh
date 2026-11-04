#!/usr/bin/env bash
# SIB revision r2 (2026-11-03; corrected negative-relation contract, decision_ia_completed_sib_review_20261103; directive_sib_pev_20261103.txt section 1): 6 from-scratch cells (SIB0 beta 0 / SIBb01 beta .1 x COCO T10W15 N44, NUS N9,
# Flickr N9; seed 42) = the selected parents' exact commands through sib_entry.py (stageSIB/cmds, make_cmds.py), queued on the GPUs given
# (stageL/run_queue_main.sh; run dirs moved to the main result/, cell logs in the bundle). SIB keeps the CURRENT architecture, so the
# existing scorer chain runs on the pre-specified final epoch (COCO e044, NUS / Flickr e009) through the DEFAULT path (no entry), plus the
# fixed view diagnostic; then the 6 new runs' own best copies are pruned by exact path and summarize_sib.py runs. No 43 / 44, no grid.
#   run_sib.sh all "<gpu> <gpu> ..."      Exits with the failing status. No test, terminal or pin access.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageSIB/r2
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageSIB_semantic_ib_r2_20261103; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out/viewdiag
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s42;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s42;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$(tag $1 $2)+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || return 1; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
score() { local ds=$1 arm=$2 k=$3 n d o; n=$(grp $ds)_s42; d=$(rdir $ds $arm) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/$arm/$k; mkdir -p $o
  [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    viewdiag) timeout 1800 nice -n 10 $ENVR $PY $TD/stageIA/ia_entry.py --ia 0 -- $TD/stageIA/view_diag.py --result_dir $d --ids_json stageRA/rcp/out/${ds}_s42.json --out $O/out/viewdiag/${arm}_${ds}_s42.json > $O/out/viewdiag/${arm}_${ds}_s42.log 2>&1;;
  esac; }
export -f tag ep grp rdir cfg score; export PY R C O ENVR TD
rc=0
case ${1:-} in
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -ge 1 ] || { echo "give the GPU list"; exit 2; }
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((8 * 1024 * 1024)) ] || { echo "disk guard: < 8 GB free (6 slim runs ~2.3 GB)"; exit 1; }
  for g in "${G[@]}"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; exit 1; }; done
  declare -A L; i=0
  for ds in coco nus flickr25k; do for arm in SIB0r2 SIBb01r2; do g=${G[$(( i % ${#G[@]} ))]}; L[$g]="${L[$g]:-} $O/cmds/$(tag $ds $arm).cmd"; i=$((i + 1)); done; done
  pids=(); for g in "${!L[@]}"; do bash $Q $g $B 7200 ${L[$g]} > $O/out/queue_gpu$g.log 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  nt=0; for ds in coco nus flickr25k; do for arm in SIB0r2 SIBb01r2; do d=$(rdir $ds $arm) && [ -s $d/epoch_ckpt/$(ep $ds)/model_state_dict.pth ] && [ -s $d/sib_stats.json ] && nt=$((nt + 1)); done; done
  echo "trained: $nt of 6"; [ $nt -eq 6 ] || { echo "run_sib all rc=1 $(date '+%F %T')"; exit 1; }
  for ds in coco nus flickr25k; do for arm in SIB0r2 SIBb01r2; do d=$(rdir $ds $arm); f=$d/model_state_dict_best.pth
    [ -f "$f" ] && [ -s $d/epoch_ckpt/$(ep $ds)/model_state_dict.pth ] && { echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints.txt; rm -f "$f"; }; done; done
  J=$O/jobs_42.txt; : > $J
  for ds in coco nus flickr25k; do for arm in SIB0r2 SIBb01r2; do for k in mideval decoding near collision viewdiag; do echo "$ds $arm $k" >> $J; done; done; done
  xargs -P 15 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
  for arm in SIB0r2 SIBb01r2; do for k in mideval decoding near collision; do n=0; for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done
    echo "scored $arm $k: $n of 3"; [ $n -eq 3 ] || rc=1; done; done
  n=$(ls $O/out/viewdiag/SIB*r2_*_s42.json 2>/dev/null | wc -l); echo "view diagnostic SIB r2: $n of 6"; [ $n -eq 6 ] || rc=1
  env -u PYTHONPATH $PY $O/summarize_sib.py || rc=1;;
*) echo "usage: run_sib.sh all \"<gpus>\""; exit 2;;
esac
echo "run_sib $1 rc=$rc $(date '+%F %T')"; exit "$rc"
