#!/usr/bin/env bash
# Stage V7 U2 v4 (2026-11-16; PREREGISTRATION_U2_V4.md): the U2ST seed-42 cells WITHOUT the usage entry gate (user decision 2026-11-16, taken
# after the v3 gate result was known). Copy of the cells half of run_u2v3.sh (kept, pinned) with: no gate stage; one arm (U2T = U2ST; U2TP =
# U2STP is not run, the caption-cluster target is on hold by the same user decision); outputs in out_v4; cell guards from the measured v3
# U2ST smoke time (985 s for 3 Flickr epochs; T = epochs x 328.3 s x opt_train rows / 4500; guard = max(1 h, 3 T) rounded up); a real-scorer
# smoke that must pass before the cells; /home floor 3,500 MiB (see the pre-registration). The cell commands are the pinned cmds_v3 files
# (same tags, same route /data/yschoi/gdna_fixedh_route/u2v3), so the source, the commands and G1 (v3, PASS) are those of v3.
#   run_u2v4.sh smoke             CPU only: the real scorers on the stored CURRENT Flickr s42 e009 and on the v3 U2ST Flickr smoke run (epoch 2)
#                                 -> out_v4_smoke/ ; summarize_u2v4.py --check-smoke writes out_v4_smoke/smoke_ok.json only if every reading parses
#                                 and the CURRENT values reproduce the recorded ones.
#   run_u2v4.sh cells "<3 gpus>"  refuses without smoke_ok.json -> 3 U2ST cells (COCO, NUS, Flickr); CURRENT x 3 seeds re-scored on CPU meanwhile ->
#                                 --check-cells -> U2ST scorers + final usage -> summarize_u2v4.py. One pass, no retry.
# Decoding AP always PYTHONHASHSEED=0. No test, terminal or official access; nothing deleted.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageV7; RR=/data/yschoi/gdna_fixedh_route/u2v3/result
OV=$O/out_v4; SO=$O/out_v4_smoke
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageV7 U2 v4 (U2ST, no entry gate): %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stageV7 U2 v4 (U2ST, no entry gate): $1" >> $STATE; }
floorm() { local fm fd; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); fd=$(( $(df -k --output=avail /data | tail -1) / 1024 ))
  [ "$fm" -ge 3500 ] && [ "$fd" -ge 20000 ] || { echo "disk floor at $1: /home $fm MiB (>= 3500), /data $fd MiB (>= 20000)"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
pins() { ( cd $O && sha256sum -c --quiet PINS_U2_v4.txt ) || { echo "pins broken"; return 1; }; }
tagof() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s$3;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s$3;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s$3;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
cell() { local g=$1 t=$2 tmo=$3 CMD rc; CMD=$(cat $O/cmds_v3/$t.cmd)
  [ "$(ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $OV/u2/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $OV/u2/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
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
      timeout 1800 nice -n 10 $ENVR $PY $O/u2_usage.py --run "$run" --ckpt $ck --out $o/$n.json > $o/$n.log 2>&1;;
    *) echo "unknown kind $k"; return 2;;
  esac; }
# score <ds> <kind> <arm: CURRENT | U2T> <seed>   (final checkpoints of the cells; the run tags of U2T carry 'v3')
score() { local ds=$1 k=$2 arm=$3 s=$4 d a; a=${arm}v3; [ "$arm" = CURRENT ] && a=""
  d=$(rdir $(tagof $ds "$a" $s)) || return 1
  score_dir $ds $k $d/epoch_ckpt/$(ep $ds) $OV/$arm/$k $(grp $ds)_s$s $OV/u2/decoder_calls.txt; }
export -f tagof ep grp rdir cfg score score_dir; export PY R RR C O OV SO ENVR TD
SUM=$O/summarize_u2v4.py
LOGN=${LOGN:-v7u2v4_cells}
rc=0
case ${1:-} in
smoke)
  pins || exit 1; floorm smoke || exit 1
  [ ! -e $SO ] || { echo "$SO exists; the smoke runs once"; exit 1; }
  mkdir -p $SO || exit 1
  cur=$(rdir $(tagof flickr25k "" 42)) || exit 1; cur=$cur/epoch_ckpt/e009; u2=$(rdir td1_flickr_V6fK64apG0PSU2Tv3SMK_s42) || exit 1
  J=$SO/jobs.txt; : > $J
  for k in mideval decoding near collision; do echo "flickr25k $k $cur $SO/CURRENT/$k flickr25k_base_s42 $SO/decoder_calls.txt" >> $J; done
  for k in mideval decoding near collision usage; do echo "flickr25k $k $u2 $SO/U2T/$k flickr25k_base_s42 $SO/decoder_calls.txt" >> $J; done
  date '+start %F %T' > $SO/times.txt
  xargs -P 9 -L 1 bash -c 'score_dir "$0" "$1" "$2" "$3" "$4" "$5"; r=$?; echo "$r|$1|$3 $(date +%T)" >> $SO/job_rc.txt; exit $r' < $J > $SO/scoring.log 2>&1 || rc=1
  date '+end %F %T' >> $SO/times.txt
  [ "$(grep -c '^0|' $SO/job_rc.txt 2>/dev/null)" = 9 ] || { echo "smoke: not 9 of 9 scorer jobs with rc 0"; rc=1; }
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM --check-smoke || rc=1; fi;;
cells)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  pins || exit 1; floorm launch || exit 1; gpufree "${G[@]}" || exit 1
  [ -s $SO/smoke_ok.json ] || { echo "no $SO/smoke_ok.json: run the smoke first"; exit 1; }
  [ ! -e $OV ] || { echo "$OV exists; the cells run once"; exit 1; }
  mkdir -p $OV/u2 || exit 1
  note "launching 3 U2ST cells (COCO, NUS, Flickr; seed 42) on GPUs ${G[*]}; guards 90000 / 21600 / 10800 s; CURRENT re-scoring on CPU meanwhile"
  pids=(); i=0
  for ds in coco nus flickr25k; do
    case $ds in coco) tmo=90000;; nus) tmo=21600;; flickr25k) tmo=10800;; esac
    cell ${G[$i]} $(tagof $ds U2Tv3 42) $tmo & pids+=($!); i=$((i + 1))
  done
  J=$OV/u2/jobs_current.txt; : > $J
  for s in 42 43 44; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k CURRENT $s" >> $J; done; done; done
  xargs -P 8 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J > $OV/u2/current_scoring.log 2>&1; crc=$?
  [ $crc -eq 0 ] || echo "CURRENT re-scoring failed rc=$crc (the cells keep training)"
  for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $crc -eq 0 ] || rc=1
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then floorm scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$OV/u2/jobs_u2.txt; : > $J
    for ds in coco nus flickr25k; do for k in mideval decoding near collision usage; do echo "$ds $k U2T 42" >> $J; done; done
    xargs -P 12 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J > $OV/u2/u2_scoring.log 2>&1 || rc=1
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM || rc=1; fi
  note "cells + scoring finished rc=$rc; cell statuses: $(tr '\n' ' ' < $OV/u2/cells.txt 2>/dev/null); summary (if rc 0): stageV7/out_v4/SUMMARY_U2.md; log /data/yschoi/gdna_p3exec_authority/runs/$LOGN.log";;
*) echo "usage: run_u2v4.sh smoke | cells \"<3 gpus>\""; exit 2;;
esac
echo "run_u2v4 ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
