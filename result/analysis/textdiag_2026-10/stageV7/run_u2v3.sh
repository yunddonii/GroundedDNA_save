#!/usr/bin/env bash
# Stage V7 U2 v3 = U2S seed-42 screen (2026-11-14; PREREGISTRATION_U2.md + PREREGISTRATION_U2_V3.md). Copy of run_u2v2.sh (kept) with the v3
# namespace (route u2v3, outputs out_v3, commands cmds_v3, pins PINS_U2_v3.txt, tags with 'v3' after the arm, summarize_u2v3.py) and the
# prospective ARMWISE admission: the common checks (G1 identity, both smokes complete) must pass; each arm whose own Flickr smoke ends with
# >= 32 of 64 codewords used on every local slot is admitted; only admitted arms run their three cells and their scorers. Exits with the
# failing status; one pass, no retry, no threshold change, no centring fallback.
#   run_u2v3.sh all "<6 gpus>"   gates on the first 3 GPUs, then (only if out_v3/gates_ok.json names at least one admitted arm) that arm's / those arms' cells.
#   run_u2v3.sh gates "<3 gpus>" preflight -> G1 (CURRENT Flickr, default-off identity) + U2T / U2TP Flickr smokes in parallel -> usage at init and
#                                 at the smoke end -> summarize_u2v3.py --check-gates (gates_report.json always; gates_ok.json only with an admitted arm)
#   run_u2v3.sh cells "<6 gpus>" refuses without a valid gates_ok.json -> 3 cells per admitted arm; CURRENT x 3 seeds re-scored on CPU meanwhile ->
#                                 --check-cells -> U2 scorers + final usage for the admitted arms -> summarize_u2v3.py
# Run dirs on /data/yschoi/gdna_fixedh_route/u2v3/result. Decoding AP always PYTHONHASHSEED=0. No test, terminal or official access; nothing deleted.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageV7; RR=/data/yschoi/gdna_fixedh_route/u2v3/result; OV=$O/out_v3
mkdir -p $OV/u2
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageV7 U2 v3 (U2S): %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stageV7 U2 v3 (U2S): $1" >> $STATE; }
floorm() { local fm fd; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); fd=$(( $(df -k --output=avail /data | tail -1) / 1024 ))
  [ "$fm" -ge 4100 ] && [ "$fd" -ge 8000 ] || { echo "disk floor at $1: /home $fm MiB (>= 4100), /data $fd MiB (>= 8000)"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
pins() { ( cd $O && sha256sum -c --quiet PINS_U2_v3.txt ) || { echo "pins broken"; return 1; }; }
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
dec0() { local ds=$1 d=$2 o=$3 n=$4 r; cfg $ds; mkdir -p "$o"
  [ -s "$o/$n.json" ] && { echo "refusing to reuse $o/$n.json"; return 1; }
  echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
  timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
  echo "$r|$d" >> "$OV/u2/decoder_calls.txt"; return $r; }
# score <ds> <kind> <arm: CURRENT | U2T | U2TP> <seed>
score() { local ds=$1 k=$2 arm=$3 s=$4 n d o a; n=$(grp $ds)_s$s; a=${arm}v3; [ "$arm" = CURRENT ] && a=""
  d=$(rdir $(tagof $ds "$a" $s)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$OV/$arm/$k; mkdir -p $o
  [ -d "$d" ] || { echo "no checkpoint dir $d"; return 1; }
  if [ "$k" = decoding ]; then dec0 $ds "$d" "$o" $n; return $?; fi
  [ -s $o/$n.json ] && { echo "refusing to reuse $o/$n.json"; return 1; }
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    usage) timeout 1800 nice -n 10 $ENVR $PY $O/u2_usage.py --run "$(dirname "$(dirname "$d")")" --ckpt epoch_ckpt/$(ep $ds)/model_state_dict.pth --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f tagof ep grp rdir cfg score dec0; export PY R RR C O OV ENVR TD
SMK() { echo td1_flickr_V6fK64apG0PS$1v3SMK_s42; }
SUM=$O/summarize_u2v3.py
LOGN=${LOGN:-v7u2v3_all}
stage() {
rc=0
case ${1:-} in
gates)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; return 2; }
  pins || exit 1; floorm preflight || exit 1; gpufree "${G[@]}" || exit 1
  [ "$(ls -d $RR/* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a U2 run dir already exists"; exit 1; }
  [ ! -e $OV/u2/cells.txt ] && [ ! -e $OV/gates_ok.json ] || { echo "earlier U2 output exists"; exit 1; }
  note "gates: G1 + two smokes on GPUs ${G[*]}"
  pids=(); cell ${G[0]} td1_flickr_V6fK64apG0PSG1U2v3_s42 1800 & pids+=($!)
  cell ${G[1]} $(SMK U2T) 1800 & pids+=($!); cell ${G[2]} $(SMK U2TP) 1800 & pids+=($!)
  for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ $rc -eq 0 ]; then
    for a in U2T U2TP; do d=$(rdir $(SMK $a)) || { rc=1; break; }
      ck=$(ls -d $d/model_state_dict.pth 2>/dev/null | head -1); [ -n "$ck" ] || { echo "no final checkpoint in $d"; rc=1; break; }
      timeout 1800 $ENVR $PY $O/u2_usage.py --run $d --init --out $OV/u2/usage_init_$a.json > $OV/u2/usage_init_$a.log 2>&1 || rc=1
      timeout 1800 $ENVR $PY $O/u2_usage.py --run $d --ckpt model_state_dict.pth --out $OV/u2/usage_smoke_$a.json > $OV/u2/usage_smoke_$a.log 2>&1 || rc=1
    done
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM --check-gates || rc=1; fi
  note "gates finished rc=$rc (admitted arms: $(env -u PYTHONPATH $PY $SUM --admitted 2>/dev/null || echo none)); report stageV7/out_v3/gates_report.json; log /data/yschoi/gdna_p3exec_authority/runs/$LOGN.log";;
cells)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  ADM=$(env -u PYTHONPATH $PY $SUM --admitted) || { echo "no valid armwise gate: out_v3/gates_ok.json is missing or invalid"; exit 1; }
  read -ra ARMS_ADM <<< "$ADM"; [ ${#ARMS_ADM[@]} -ge 1 ] && [ ${#ARMS_ADM[@]} -le 2 ] || { echo "bad admitted list: $ADM"; exit 1; }
  for arm in "${ARMS_ADM[@]}"; do [ "$arm" = U2T ] || [ "$arm" = U2TP ] || { echo "unknown admitted arm $arm"; exit 1; }; done
  pins || exit 1; floorm launch || exit 1; gpufree "${G[@]}" || exit 1
  note "admitted arms: ${ARMS_ADM[*]}; launching $(( 3 * ${#ARMS_ADM[@]} )) cells on GPUs ${G[*]:0:$(( 3 * ${#ARMS_ADM[@]} ))}; CURRENT re-scoring on CPU meanwhile"
  pids=(); i=0
  for arm in "${ARMS_ADM[@]}"; do for ds in coco nus flickr25k; do
    tmo=3600; [ $ds = coco ] && tmo=14400
    cell ${G[$i]} $(tagof $ds ${arm}v3 42) $tmo & pids+=($!); i=$((i + 1))
  done; done
  J=$OV/u2/jobs_current.txt; : > $J
  for s in 42 43 44; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k CURRENT $s" >> $J; done; done; done
  xargs -P 8 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J > $OV/u2/current_scoring.log 2>&1; crc=$?
  for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $crc -eq 0 ] || { echo "CURRENT re-scoring failed rc=$crc"; rc=1; }
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then floorm scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$OV/u2/jobs_u2.txt; : > $J
    for arm in "${ARMS_ADM[@]}"; do for ds in coco nus flickr25k; do for k in mideval decoding near collision usage; do echo "$ds $k $arm 42" >> $J; done; done; done
    xargs -P 12 -L 1 bash -c 'score "$0" "$1" "$2" "$3"' < $J > $OV/u2/u2_scoring.log 2>&1 || rc=1
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $SUM || rc=1; fi
  note "cells + scoring finished rc=$rc (admitted arms: ${ARMS_ADM[*]}); summary (if rc 0): stageV7/out_v3/SUMMARY_U2.md; log /data/yschoi/gdna_p3exec_authority/runs/$LOGN.log";;
*) echo "usage: run_u2v3.sh gates \"<3 gpus>\" | cells \"<6 gpus>\" | all \"<6 gpus>\""; return 2;;
esac
echo "run_u2v3 ${1:-} rc=$rc $(date '+%F %T')"; return "$rc"
}
if [ "${1:-}" = all ]; then
  read -ra A <<< "${2:-}"; [ ${#A[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  stage gates "${A[0]} ${A[1]} ${A[2]}"; r=$?
  if [ $r -ne 0 ] || ! env -u PYTHONPATH $PY $SUM --admitted > /dev/null 2>&1; then note "v3 gates: no arm admitted or a common check failed (rc=$r); cells NOT started"; echo "run_u2v3 all rc=$r (stopped after gates)"; exit 1; fi
  stage cells "${A[*]}"; r=$?; echo "run_u2v3 all rc=$r $(date '+%F %T')"; exit $r
fi
stage "$@"; exit $?
