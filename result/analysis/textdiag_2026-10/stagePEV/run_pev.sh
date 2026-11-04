#!/usr/bin/env bash
# PEV (2026-11-03; directive_sib_pev_20261103.txt section 2): seed-42 from-scratch cells = the selected parents' exact commands + new tag +
# pev_entry.py --pev mean|lse (stagePEV/cmds, make_cmds.py); one GPU per cell from the given list through stageL/run_queue_main.sh (waves when
# fewer than 6 GPUs are given); then, on the pre-specified final epoch (COCO e044, NUS / Flickr e009), the existing scorer chain through
# pev_entry.py with the run's own mode (+ postbio BIOG), the view diagnostic, per-row DB codes (also for CURRENT, --pev off), and
# summarize_pev.py. TAU_SOURCE must be given explicitly (fresh_init = the directive's rule; trained_parent_reference = the alternative in
# CRITIQUE.md, needs a supervision decision) and is exported to training AND scoring. No automatic 43 / 44, no grid. Exits with the failing
# status. No test, terminal or pin access; deletes only these 6 runs' best copies (exact paths, digests recorded).
#   run_pev.sh <fresh_init|trained_parent_reference> <gpu> [<gpu> ...]
set -u
TAU=${1:-}; shift || true
case "$TAU" in fresh_init|trained_parent_reference) ;; *) echo "usage: run_pev.sh <fresh_init|trained_parent_reference> <gpu>..."; exit 2;; esac
[ $# -ge 1 ] || { echo "no GPU given"; exit 2; }
GPUS=("$@"); export PEV_TAU_SOURCE=$TAU
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stagePEV
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePEV_patch_evidence_20261103; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out/viewdiag $O/out/codes
echo "PEV_TAU_SOURCE=$TAU GPUS=${GPUS[*]} $(date '+%F %T')" | tee -a $B/launch.txt
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP PEV_TAU_SOURCE=$TAU OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
arm() { case $1 in mean) echo PEVM;; lse) echo PEVL;; esac; }
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$(arm $2)_N44_s42;; nus) echo td1_nus_V6fK64apG0PS$(arm $2)_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PS$(arm $2)_N9_s42;; esac; }
ptag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15_N44_s42;; nus) echo td1_nus_V6fK64apG0PS_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PS_N9_s42;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || return 1; echo "${M[0]}/epoch_ckpt/$2"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
score() { local ds=$1 mode=$2 k=$3 n d o W; n=$(grp $ds)_s42; cfg $ds
  if [ $mode = off ]; then d=$(rdir $(ptag $ds) $(ep $ds)) || return 1; else d=$(rdir $(tag $ds $mode) $(ep $ds)) || return 1; fi
  o=$O/out/$(arm $mode)/$k; [ $mode = off ] && o=$O/out/CURRENT/$k; mkdir -p $o; [ -s $o/$n.json ] || [ -s $o/$n.npz ] && return 0
  W="$PY $O/pev_entry.py --pev $mode --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    viewdiag) timeout 1800 nice -n 10 $ENVR $W $TD/stageIA/view_diag.py --result_dir $d --ids_json stageRA/rcp/out/${ds}_s42.json --out $o/$n.json > $o/$n.log 2>&1;;
    codes) timeout 3600 nice -n 10 $ENVR $W $O/pev_codes.py --result_dir $d --ids_json stageRA/rcp/out/${ds}_s42.json --out $o/$n.npz > $o/$n.log 2>&1;;
  esac; }
export -f arm tag ptag ep grp rdir cfg score; export PY R C O ENVR TD
rc=0
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((6 * 1024 * 1024)) ] || { echo "disk guard: < 6 GB free (6 compact runs ~1 GB)"; exit 1; }
for g in "${GPUS[@]}"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g) || exit 1
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; exit 1; }; done
CELLS=(); for mode in mean lse; do for ds in coco nus flickr25k; do CELLS+=("$O/cmds/$(tag $ds $mode).cmd"); done; done
ng=${#GPUS[@]}; pids=()
for ((i = 0; i < ng; i++)); do q=(); for ((j = i; j < ${#CELLS[@]}; j += ng)); do q+=("${CELLS[$j]}"); done
  env PEV_TAU_SOURCE=$TAU bash $Q ${GPUS[$i]} $B 5400 "${q[@]}" > $O/out/queue_gpu${GPUS[$i]}.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p || rc=1; done
nt=0; for mode in mean lse; do for ds in coco nus flickr25k; do d=$(rdir $(tag $ds $mode) $(ep $ds)) && [ -s $d/model_state_dict.pth ] && nt=$((nt + 1)); done; done
echo "trained: $nt of 6"; [ $nt -eq 6 ] || { echo "run_pev rc=1 $(date '+%F %T')"; exit 1; }
nr=0; for mode in mean lse; do for ds in coco nus flickr25k; do grep -q "^\[pev\] mode=$mode; image calls [1-9]" $B/$(tag $ds $mode).log && nr=$((nr + 1)); done; done
echo "cell logs with PEV image calls > 0: $nr of 6"; [ "$nr" -eq 6 ] || rc=1
ne=0; for mode in mean lse; do for ds in coco nus flickr25k; do d=$(rdir $(tag $ds $mode) $(ep $ds)); f=$(dirname $(dirname $d))/model_state_dict.pth
  $PY -c "import sys; sys.path.insert(0, '$TD/stageCK'); import compact_save as c; sys.exit(0 if c.check_equal('$f', '$d/model_state_dict.pth') else 1)" && ne=$((ne + 1)); done; done
echo "compact final == final-epoch slim checkpoint: $ne of 6" | tee -a $B/launch.txt; [ "$ne" -eq 6 ] || rc=1
for mode in mean lse; do for ds in coco nus flickr25k; do f=$(ls $R/*_$(tag $ds $mode)+bs+64+e+60+proj_lr+0.001/model_state_dict_best.pth 2>/dev/null)
  [ -n "$f" ] && [ -s "$(rdir $(tag $ds $mode) $(ep $ds))/model_state_dict.pth" ] && { echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints.txt; rm -f "$f"; }; done; done
J=$O/jobs_42.txt; : > $J
for ds in coco nus flickr25k; do echo "$ds off codes" >> $J; for mode in mean lse; do for k in mideval decoding near collision viewdiag codes; do echo "$ds $mode $k" >> $J; done; done; done
xargs -P 16 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
for a in PEVM PEVL; do for k in mideval decoding near collision viewdiag; do n=$(ls $O/out/$a/$k/*_s42.json 2>/dev/null | wc -l); echo "scored $a $k: $n of 3"; [ $n -eq 3 ] || rc=1; done
  n=$(ls $O/out/$a/codes/*_s42.npz 2>/dev/null | wc -l); echo "codes $a: $n of 3"; [ $n -eq 3 ] || rc=1; done
n=$(ls $O/out/CURRENT/codes/*_s42.npz 2>/dev/null | wc -l); echo "codes CURRENT: $n of 3"; [ $n -eq 3 ] || rc=1
bad=$(for a in PEVM PEVL; do m=$([ $a = PEVM ] && echo mean || echo lse); for k in mideval decoding near collision viewdiag codes; do for f in $O/out/$a/$k/*_s42.log; do
  grep -q "^\[pev\] mode=$m; image calls [1-9]" $f || echo $f; done; done; done | wc -l)
echo "PEV scorer logs without PEV image calls: $bad"; [ "$bad" -eq 0 ] || rc=1
env -u PYTHONPATH $PY $O/summarize_pev.py --seeds 42 || rc=1
echo "run_pev rc=$rc $(date '+%F %T')"; exit "$rc"
