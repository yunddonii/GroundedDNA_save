#!/usr/bin/env bash
# RG8 (2026-11-02; decision_r4_rg8_20261102.txt): from-scratch training with the parents' exact commands + --routing_regions 8 (rg8_entry.py),
# one idle GPU per cell through stageL/run_queue_main.sh (run dir moved to the main result/, recorded in the bundle's eval_runs.txt); default-off
# 1-epoch reproductions for COCO / NUS beside the seed-42 cells; then the scorer chain on the final epoch through rg8_entry.py --routing_regions 8
# (+ postbio BIOG where the existing chain uses it); summarize_rg8.py --gate; on PASS 3 / 3 seeds 43 / 44 (6 cells) and the 3-seed summary.
#   run_rg8.sh all       Exits with the failing status. No test, terminal or pin access.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageRG8
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageRG8_region_router_20261102; Q=$TD/stageL/run_queue_main.sh; mkdir -p $B $O/out
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15RG8_N44_s$2;; nus) echo td1_nus_V6fK64apG0PSRG8_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PSRG8_N9_s$2;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$(tag $1 $2)+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || return 1; echo "${M[0]}/epoch_ckpt/$(ep $1)"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
score() { local ds=$1 s=$2 k=$3 n d o W; n=$(grp $ds)_s$s; d=$(rdir $ds $s) || return 1; cfg $ds; o=$O/out/$k; mkdir -p $o; [ -s $o/$n.json ] && return 0
  W="$PY $O/rg8_entry.py --routing_regions 8 --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f tag ep grp rdir cfg score; export PY R C O ENVR
cells() { local seeds="$1" rc=0 pids=() i=0 G ds s need
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((20 * 1024 * 1024)) ] || { echo "disk guard"; return 1; }
  need=$(( 3 * $(echo $seeds | wc -w) )); mapfile -t G < <(freeg); [ ${#G[@]} -ge $need ] || { echo "need $need idle GPUs, found ${#G[@]}"; return 1; }
  for s in $seeds; do for ds in coco nus flickr25k; do
    bash $Q ${G[$i]} $B 5400 $O/cmds/$(tag $ds $s).cmd > $O/out/queue_$(tag $ds $s).log 2>&1 & pids+=($!); i=$((i + 1)); done; done
  if [ "$seeds" = "42" ] && [ ${#G[@]} -ge 5 ]; then                    # default-off 1-epoch reproductions (control parity), separate GPUs
    for t in td1_coco_RG8SMK0_s42 td1_nus_RG8SMK0_s42; do
      ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=${G[$i]} GDNA_NUM_SEMANTIC_PARTS=5 \
          /home/yschoi/.conda/envs/dna_hashing/bin/$(cat $O/smoke/$t.cmd) > $O/smoke/$t.log 2>&1 ) & pids+=($!); i=$((i + 1)); done
  fi
  for p in "${pids[@]}"; do wait $p || rc=1; done
  local nt=0; for s in $seeds; do for ds in coco nus flickr25k; do d=$(rdir $ds $s) && [ -s $d/model_state_dict.pth ] && nt=$((nt + 1)); done; done
  echo "trained: $nt of $need"; [ $nt -eq $need ] || return 1
  for f in $R/*RG8_N*_s4[234]+bs*/model_state_dict_best.pth; do [ -f "$f" ] && { echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints.txt; rm -f "$f"; }; done
  local J=$O/jobs_$(echo $seeds | tr ' ' _).txt; : > $J
  for s in $seeds; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $s $k" >> $J; done; done; done
  xargs -P 16 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
  for k in mideval decoding near collision; do local n=0; for s in $seeds; do for ds in coco nus flickr25k; do [ -s $O/out/$k/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done
    echo "scored $k: $n of $need"; [ $n -eq $need ] || rc=1; done
  local bad=$(for s in $seeds; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do f=$O/out/$k/$(grp $ds)_s$s.log
    grep -q "^\[rg8\] routing_regions=8; region-router calls [1-9]" $f || echo $f; done; done; done | wc -l)
  echo "scorer logs without region-router calls: $bad"; [ "$bad" -eq 0 ] || rc=1
  return $rc; }
rc=0
case ${1:-} in
all)
  cells "42" || { echo "seed-42 cells incomplete"; echo "run_rg8 all rc=1 $(date '+%F %T')"; exit 1; }
  env -u PYTHONPATH $PY $O/summarize_rg8.py --seeds 42 --gate; g=$?
  if [ $g -eq 0 ]; then echo "seed-42 gate PASS 3 / 3 -> seeds 43 44"; cells "43 44" || rc=1; env -u PYTHONPATH $PY $O/summarize_rg8.py --seeds 42 43 44 || rc=1
  elif [ $g -eq 3 ]; then echo "seed-42 gate FAIL -> no expansion"; else echo "seed-42 summary incomplete / hold rc=$g"; rc=1; fi;;
*) echo "usage: run_rg8.sh all"; exit 2;;
esac
echo "run_rg8 $1 rc=$rc $(date '+%F %T')"; exit "$rc"
