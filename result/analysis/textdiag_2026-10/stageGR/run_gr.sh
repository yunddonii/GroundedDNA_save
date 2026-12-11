#!/usr/bin/env bash
# GR (2026-11-03; directive_global_residual_20261103.txt). Fixed: R ridge .001 on half A (clean + aug0 + aug1), H 768-128-64 (last layer 0),
# delta .01, temp 1, 200 steps, batch 64, Adam 1e-4, wd 0, tau .3, last step; arms G (y) and GR (y - XW) trained in one process per dataset.
#   run_gr.sh all : seed-42 only (no automatic 43 / 44): train on 3 idle GPUs -> CPU scoring: eval_gr half B (CURRENT / G / GR) + per arm
#                   offline_mideval / codon_word_decoding under postbio BIOG + codon_distance_sharing + collision_decomp through gr_score.py
#                   -> summarize_gr.py. Exits with the failing status. No test, terminal, refit or pin access; no checkpoint deletion.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense
O=$TD/stageGR; HB=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGR_global_residual_20261103/H
mkdir -p $O/out/{train,evalB} $O/out/{G,GR}/{mideval,decoding,near/gstrat,collision} $HB
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
par() { case $1 in
  coco) echo "$R/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044";;
  nus) echo "$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";;
  flickr25k) echo "$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s$2+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009";; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
hdir() { echo "$HB/$(grp $1)_s$2"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
score() { local ds=$1 s=$2 arm=$3 k=$4 n P HD W; n=$(grp $ds)_s$s; P=$(par $ds $s); HD=$(hdir $ds $s); cfg $ds
  if [ $k = evalB ]; then [ -s $O/out/evalB/$n.json ] && return 0
    timeout 5400 nice -n 10 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 GDNA_NUM_SEMANTIC_PARTS=5 $PY $O/eval_gr.py --parent $P --H_dir $HD --ids_json stageRA/rcp/out/${ds}_s$s.json --out $O/out/evalB/$n.json > $O/out/evalB/$n.log 2>&1; return; fi
  local D=$O/out/$arm; [ -s $D/$k/$n.json ] && return 0
  W="$PY $O/gr_score.py --H_dir $HD --arm $arm --"
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $P --out $D/mideval/$n.json > $D/mideval/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $W stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir $P --caption_file $REF/$CAPF --out $D/decoding/$n.json > $D/decoding/$n.log 2>&1;;
    near) timeout 3600 nice -n 10 $ENVR $W stageRA/codon_distance_sharing.py --dist_out $D/near/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $P --out $D/near/gstrat/$n.json > $D/near/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $W stageRA/collision_decomp.py --result_dir $P --out $D/collision/$n.json > $D/collision/$n.log 2>&1;;
  esac; }
export -f par grp hdir cfg score; export PY R C O HB ENVR
cells() { local s=42 rc=0 pids=() i=0 ds G need=3
  fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((15 * 1024 * 1024)) ] || { echo "disk guard: < 15 GB free (new artifacts ~10 MB; directive budget 1 GB)"; return 1; }
  mapfile -t G < <(freeg); [ ${#G[@]} -ge 3 ] || { echo "fewer than 3 idle GPUs: ${G[*]}"; return 1; }
  for ds in coco nus flickr25k; do
    d=$(hdir $ds $s); [ -s $d/H_GR.pt ] && [ -s $d/gr_train_final.json ] && { echo "exists: $d"; continue; }
    g=${G[$i]}; i=$((i + 1))
    timeout 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 $PY $O/gr.py train --result_dir $(par $ds $s) \
      --out_dir $d --ids_json stageRA/rcp/out/${ds}_s$s.json --steps 200 --bs 64 --lr 1e-4 --tau 0.3 --seed $s > $O/out/train/$(grp $ds)_s$s.log 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  local nt=0; for ds in coco nus flickr25k; do d=$(hdir $ds $s); [ -s $d/R.npz ] && [ -s $d/H_G.pt ] && [ -s $d/H_GR.pt ] && [ -s $d/gr_train_final.json ] && nt=$((nt + 1)); done
  echo "trained: $nt of $need"; [ $nt -eq $need ] || return 1
  local J=$O/jobs_42.txt; : > $J
  for ds in coco nus flickr25k; do echo "$ds $s ALL evalB" >> $J; for arm in G GR; do for k in mideval decoding near collision; do echo "$ds $s $arm $k" >> $J; done; done; done
  xargs -P 18 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J || rc=1
  local n=0; for ds in coco nus flickr25k; do [ -s $O/out/evalB/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; echo "scored evalB: $n of $need"; [ $n -eq $need ] || rc=1
  for arm in G GR; do for k in mideval decoding near collision; do n=0; for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s$s.json ] && n=$((n + 1)); done
    echo "scored $arm $k: $n of $need"; [ $n -eq $need ] || rc=1; done; done
  local f=$(grep -L "\[gr_score\] arm G[R]* patch calls [1-9][0-9]*, rows [0-9]*, local mismatches 0, biog re-apply changes 0" $O/out/{G,GR}/{mideval,decoding,near,collision}/*.log 2>/dev/null | wc -l)
  local nl=$(ls $O/out/{G,GR}/{mideval,decoding,near,collision}/*.log 2>/dev/null | wc -l)
  echo "scorer logs: $nl; without a clean patch line: $f"; [ "$f" -eq 0 ] && [ "$nl" -eq 24 ] || rc=1
  return $rc; }
rc=0
case ${1:-} in
all)
  cells || { echo "seed-42 cells incomplete"; echo "run_gr all rc=1 $(date '+%F %T')"; exit 1; }
  env -u PYTHONPATH $PY $O/summarize_gr.py --seeds 42; rc=$?;;
*) echo "usage: run_gr.sh all"; exit 2;;
esac
echo "run_gr $1 rc=$rc $(date '+%F %T')"; exit "$rc"
