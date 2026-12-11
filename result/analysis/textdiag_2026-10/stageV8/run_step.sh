#!/usr/bin/env bash
# Stage V8 (2026-11-17; PREREGISTRATION.md): one arm of the step-wise before / after comparison. Generic copy of stageV7/run_u2v4.sh (kept,
# pinned): the arm is a parameter, CURRENT is not re-scored (stageV7/out_v4/CURRENT is the before side, digest-pinned), the cell guards come
# from the arm's own measured smoke, and the smoke is a real training cell through this launcher path.
#   run_step.sh smoke ARM GPU          one Flickr cell (epochs 0-1) + the five scorers on it (CPU) -> compare_step.py --check-smoke
#                                      -> out/<ARM>_smoke/smoke_ok.json (with the guards). Runs once per arm.
#   run_step.sh cells ARM "<3 gpus>"   refuses without smoke_ok.json -> 3 cells (COCO, NUS, Flickr; seed 42) -> --check-cells -> scorers (CPU)
#                                      -> compare_step.py ARM -> out/<ARM>/COMPARE.md. One pass, no retry.
# Decoding AP always PYTHONHASHSEED=0. No test, terminal or official access; nothing deleted.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageV8; RR=/data/yschoi/gdna_fixedh_route/steps/result
MODE=${1:-}; ARM=${2:-}; [[ "$ARM" =~ ^[A-Z][A-Z0-9]{1,11}$ ]] || { echo "usage: run_step.sh smoke ARM GPU | cells ARM \"<3 gpus>\""; exit 2; }
OV=$O/out/$ARM; CU=$O/out/CURRENT/usage
SMKT=$(cd $O && $PY -c "import sys, gen_step as G; print(G.smoke_tag(sys.argv[1])); print(G.smoke_dir(sys.argv[1]))" $ARM) || exit 2
SO=$O/out/$(echo "$SMKT" | sed -n 2p); SMTAG=$(echo "$SMKT" | sed -n 1p)
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageV8 %s: %s ===\n' "$now" "$ARM" "$1" >> $REPLY; printf '%s\n' "- $now: stageV8 $ARM: $1" >> $STATE; }
floorm() { local fm fd; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); fd=$(( $(df -k --output=avail /data | tail -1) / 1024 ))
  [ "$fm" -ge 3500 ] && [ "$fd" -ge 20000 ] || { echo "disk floor at $1: /home $fm MiB (>= 3500), /data $fd MiB (>= 20000)"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g) || return 1; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
pins() { ( cd $O && sha256sum -c --quiet PINS_$ARM.txt ) || { echo "pins broken"; return 1; }; }
tagof() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s$3;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s$3;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s$3;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
# cell <gpu> <tag> <timeout s> <log dir>
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $O/cmds/$t.cmd) || return 1
  [ "$(ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; echo "97|$t" >> $ld/cells.txt; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $ld/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
# score_dir <ds> <kind> <checkpoint dir (args.txt + model_state_dict.pth)> <out dir> <name> <call list>
score_dir() { local ds=$1 k=$2 d=$3 o=$4 n=$5 calls=$6 r run ck; cfg $ds; mkdir -p $o
  [ -f "$d/model_state_dict.pth" ] && [ -f "$d/args.txt" ] || { echo "no checkpoint dir $d"; return 1; }
  [ -s $o/$n.json ] && { echo "refusing to reuse $o/$n.json"; return 1; }
  case $k in
    decoding) echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
      timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
      echo "$r|$d" >> "$calls"; return $r;;
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    usage) if [ "$(basename "$(dirname "$d")")" = epoch_ckpt ]; then run=$(dirname "$(dirname "$d")"); ck=epoch_ckpt/$(basename "$d")/model_state_dict.pth; else run=$d; ck=model_state_dict.pth; fi
      timeout 1800 nice -n 10 $ENVR $PY $TD/stageV7/u2_usage.py --run "$run" --ckpt $ck --out $o/$n.json > $o/$n.log 2>&1;;
    *) echo "unknown kind $k"; return 2;;
  esac; }
# score <ds> <kind> <arm suffix ("" = CURRENT)> <out root> <arm dir name>   (final epoch checkpoint of the seed-42 cell)
score() { local ds=$1 k=$2 a=$3 root=$4 nm=$5 d; d=$(rdir $(tagof $ds "$a" 42)) || return 1
  score_dir $ds $k $d/epoch_ckpt/$(ep $ds) $root/$nm/$k $(grp $ds)_s42 $root/decoder_calls.txt; }
export -f tagof ep grp rdir cfg score score_dir; export PY R RR C O OV SO CU ENVR TD ARM
CMP=$O/compare_step.py
LOGN=${LOGN:-v8_${ARM}_$MODE}
rc=0
case $MODE in
smoke)
  g=${3:-}; [[ "$g" =~ ^[0-9]+$ ]] || { echo "give one GPU"; exit 2; }
  pins || exit 1; floorm smoke || exit 1; gpufree $g || exit 1
  [ ! -e $SO ] || { echo "$SO exists; the smoke runs once"; exit 1; }
  mkdir -p $SO || exit 1
  t=$SMTAG
  echo "start $(date +%s)" > $SO/times.txt
  cell $g $t 3600 $SO || rc=1
  echo "end $(date +%s)" >> $SO/times.txt
  if [ $rc -eq 0 ]; then
    d=$(rdir $t) || rc=1
  fi
  if [ $rc -eq 0 ]; then
    J=$SO/jobs.txt; : > $J
    for k in mideval decoding near collision usage; do echo "flickr25k $k $d $SO/$ARM/$k flickr25k_base_s42 $SO/decoder_calls.txt" >> $J; done
    xargs -P 5 -L 1 bash -c 'score_dir "$0" "$1" "$2" "$3" "$4" "$5"; r=$?; echo "$r|$1 $(date +%T)" >> $SO/job_rc.txt; exit $r' < $J > $SO/scoring.log 2>&1 || rc=1
    [ "$(grep -c '^0|' $SO/job_rc.txt 2>/dev/null)" = 5 ] || { echo "smoke: not 5 of 5 scorer jobs with rc 0"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $CMP --check-smoke $ARM || rc=1; fi;;
cells)
  read -ra G <<< "${3:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  pins || exit 1; floorm launch || exit 1; gpufree "${G[@]}" || exit 1
  [ -s $SO/smoke_ok.json ] || { echo "no $SO/smoke_ok.json: run the smoke first"; exit 1; }
  [ ! -e $OV ] || { echo "$OV exists; the cells run once"; exit 1; }
  mapfile -t TMO < <($PY -c "import json,sys; g=json.load(open(sys.argv[1]))['guards_s']; print(g['coco_T10W15']); print(g['nus_base']); print(g['flickr25k_base'])" $SO/smoke_ok.json)
  [ ${#TMO[@]} -eq 3 ] && [[ "${TMO[0]}" =~ ^[0-9]+$ && "${TMO[1]}" =~ ^[0-9]+$ && "${TMO[2]}" =~ ^[0-9]+$ ]] || { echo "no guards in smoke_ok.json"; exit 1; }
  mkdir -p $OV/run || exit 1
  note "launching 3 cells (COCO, NUS, Flickr; seed 42) on GPUs ${G[*]}; guards ${TMO[*]} s"
  pids=(); i=0
  for ds in coco nus flickr25k; do
    cell ${G[$i]} $(tagof $ds $ARM 42) ${TMO[$i]} $OV/run & pids+=($!); i=$((i + 1))
  done
  # the before side's usage reading (first 1,000 opt_train rows) is read once for the whole stage; an existing file is kept, not re-read
  crc=0
  for ds in coco nus flickr25k; do
    if [ ! -s $CU/$(grp $ds)_s42.json ]; then score $ds usage "" $O/out CURRENT || crc=1; fi
  done > $OV/run/current_usage.log 2>&1
  [ $crc -eq 0 ] || echo "CURRENT usage reading failed (the cells keep training)"
  for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $crc -eq 0 ] || rc=1
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $CMP --check-cells $ARM || rc=1; fi
  if [ $rc -eq 0 ]; then floorm scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$OV/run/jobs.txt; : > $J
    for ds in coco nus flickr25k; do for k in mideval decoding near collision usage; do echo "$ds $k $ARM $O/out $ARM" >> $J; done; done
    xargs -P 15 -L 1 bash -c 'score "$0" "$1" "$2" "$3" "$4"' < $J > $OV/run/scoring.log 2>&1 || rc=1
    n=$(ls $OV/{mideval,decoding,near,collision,usage}/*_s42.json 2>/dev/null | wc -l); [ "$n" = 15 ] || { echo "scoring: $n of 15 outputs"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $CMP $ARM || rc=1; fi
  note "cells + scoring finished rc=$rc; cell statuses: $(tr '\n' ' ' < $OV/run/cells.txt 2>/dev/null); comparison (if rc 0): stageV8/out/$ARM/COMPARE.md; log ${GDNA_TMUX_STATE_DIR:-/data/yschoi/gdna_p3exec_authority/runs}/$LOGN.log";;
*) echo "usage: run_step.sh smoke ARM GPU | cells ARM \"<3 gpus>\""; exit 2;;
esac
echo "run_step $MODE $ARM rc=$rc $(date '+%F %T')"; exit "$rc"
