#!/usr/bin/env bash
# PCS: PCM1 with two fixed multipliers (2026-11-05; decision_pcm_completed_scale_followup_20261105; PREREGISTRATION.md here). Generated from the PCM runner. Exits with the failing status.
#   run_pcs.sh preflight "<3 gpus>"   pins, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pcs.sh smoke <gpu>            one two-epoch Flickr smoke under smoke_probe.py -> summarize_pcs.py --check-smoke (ratios .95-1.05 on the original initial inputs)
#   run_pcs.sh all "<3 gpus>"         refuses without out/smoke_ok.json -> 3 cells (seed 42) -> --check-cells -> 12 scorers -> summarize_pcs.py
# Run dirs on /data/yschoi/gdna_fixedh_route/pcs/result. Decoding AP always PYTHONHASHSEED=0. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stagePCS; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcs/result; mkdir -p $O/out
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md; ST=/data/yschoi/gdna_p3exec_authority/runs/pcs_cells.status
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
TS=td1_flickr_V6fK64apG0PSPCS1SMK_s42
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCS: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stagePCS: $1" >> $STATE; }
floorm() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge "$1" ] || { echo "disk floor: $fm MiB free on /home < $1 MiB at $2"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s42;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s42;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
# one training cell; an earlier run dir with this tag anywhere is refused; a probe prefix is used only by the smokes
cell() { local g=$1 t=$2 tmo=$3 pre=${4:-} CMD rc; CMD=$(cat $O/cmds/$t.cmd)
  [ "$(ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; echo "PROBE=$pre"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python $pre ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $O/out/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $O/out/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
# one decoder call with PYTHONHASHSEED=0 on this command only; an existing output is reused only if its log starts with the hash line, otherwise refused (never a silent stale reuse)
dec0() { local ds=$1 d=$2 o=$3 n r; n=$(grp $ds)_s42; cfg $ds; mkdir -p "$o"
  if [ -s "$o/$n.json" ]; then head -1 "$o/$n.log" 2>/dev/null | grep -qx "\[hash\] PYTHONHASHSEED=0" || { echo "refusing stale decoder output without hash 0: $o/$n.json"; return 1; }; return 0; fi
  echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
  timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
  echo "0|$r|$d" >> "$O/out/decoder_calls.txt"; return $r; }
score() { local ds=$1 k=$2 arm=$3 n d o; n=$(grp $ds)_s42
  d=$(rdir $(tag $ds $arm)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/$arm/$k; mkdir -p $o
  if [ "$k" = decoding ]; then dec0 $ds "$d" "$o"; return $?; fi
  [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f tag ep grp rdir cfg score dec0; export PY R RR C O ENVR TD
rc=0
case ${1:-} in
preflight)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  [ ! -e $ST ] || { echo "$ST already exists"; exit 1; }
  [ "$(ls -d $RR/*PCS* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCS run dir already exists"; exit 1; }
  [ ! -e $O/out/cells.txt ] && [ ! -e $O/out/smoke_ok.json ] || { echo "earlier stagePCS output exists"; exit 1; }
  pgrep -f "stagePCS/monitor_pcs.sh" > /dev/null || { echo "monitor not running"; exit 1; }
  floorm 4120 preflight || exit 1
  fd=$(( $(df -k --output=avail /data | tail -1) / 1024 )); [ "$fd" -ge 5000 ] || { echo "/data free $fd MiB < 5000"; exit 1; }
  gpufree "${G[@]}" || exit 1
  [ "$(date '+%Y%m%d%H%M')" -le 202611061230 ] || { echo "past the latest start 2026-11-06 12:30 KST"; exit 1; }
  echo "preflight ok: GPUs ${G[*]}; /home free $(( $(df -k --output=avail /home | tail -1) / 1024 )) MiB; /data free $fd MiB";;
smoke)
  g=${2:-}; [ -n "$g" ] || { echo "give a GPU"; exit 2; }; gpufree $g || exit 1; floorm 4100 smoke || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  P=$O/out/smoke_probe; mkdir -p $P
  cell $g $TS 1800 "$O/smoke_probe.py --expect clean --out $P/$TS.json --" || rc=1
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcs.py --check-smoke || rc=1; fi;;
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  [ -s $O/out/smoke_ok.json ] || { echo "no passed smoke: out/smoke_ok.json is missing"; exit 1; }
  floorm 4100 launch || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  note "smoke passed; launching 3 cells on GPUs ${G[*]}"
  i=0; pids=()
  for arm in PCS1; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $arm) $tmo & pids+=($!); i=$((i + 1)); done; done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcs.py --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then floorm 4100 scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$O/jobs_pcs.txt; : > $J
    for arm in PCS1; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k $arm" >> $J; done; done; done
    xargs -P 12 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
    for k in mideval decoding near collision; do n=0; for arm in PCS1; do for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done
    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 3)"; [ "$n" -eq 3 ] || rc=1
  fi
  if [ $rc -eq 0 ]; then floorm 4100 summary || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcs.py || rc=1; fi
  note "runner finished rc=$rc; summary (if rc 0): stagePCS/SUMMARY_PCS.md; log /data/yschoi/gdna_p3exec_authority/runs/pcs_cells.log";;
*) echo "usage: run_pcs.sh preflight \"<3 gpus>\" | smoke <gpu> | all \"<3 gpus>\""; exit 2;;
esac
echo "run_pcs ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
