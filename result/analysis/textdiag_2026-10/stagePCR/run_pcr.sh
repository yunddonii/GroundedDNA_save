#!/usr/bin/env bash
# PCR: fixed-recipe PCT replication, seeds 43 and 44 (2026-11-05; decision_pct_completed_repeat_20261105; PREREGISTRATION.md here). Exits with the failing status.
#   run_pcr.sh preflight "<6 gpus>"   pins, references, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pcr.sh all "<6 gpus>"         6 cells -> --check-cells -> 24 candidate scorers + 6 CURRENT hash-0 decoders -> summarize_pcr.py. The passed PCT smoke is reused; no new GPU smoke.
# Run dirs on /data/yschoi/gdna_fixedh_route/pcr/result. Decoding AP always PYTHONHASHSEED=0. Only admitted validation checkpoints. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stagePCR; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcr/result; mkdir -p $O/out
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md; ST=/data/yschoi/gdna_p3exec_authority/runs/pcr_cells.status
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCR: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stagePCR: $1" >> $STATE; }
floorm() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge "$1" ] || { echo "disk floor: $fm MiB free on /home < $1 MiB at $2"; return 1; }; }
gpufree() { for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s$2;; nus) echo td1_nus_V6fK64apG0PSPCT0_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PSPCT0_N9_s$2;; esac; }
ptag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15_N44_s$2;; nus) echo td1_nus_V6fK64apG0PS_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PS_N9_s$2;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
curd() { local M; mapfile -t M < <(ls -d $R/*_$(ptag $1 $2)+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "parent $1 s$2: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}/epoch_ckpt/$(ep $1)"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
cell() { local g=$1 t=$2 tmo=$3 CMD rc; CMD=$(cat $O/cmds/$t.cmd)
  [ "$(ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $O/out/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $O/out/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
# one decoder call with PYTHONHASHSEED=0 on this command only; an existing output is reused only if its log starts with the hash line, otherwise refused
dec0() { local ds=$1 s=$2 d=$3 o=$4 n r; n=$(grp $ds)_s$s; cfg $ds; mkdir -p "$o"
  if [ -s "$o/$n.json" ]; then head -1 "$o/$n.log" 2>/dev/null | grep -qx "\[hash\] PYTHONHASHSEED=0" || { echo "refusing stale decoder output without hash 0: $o/$n.json"; return 1; }; return 0; fi
  echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
  timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
  echo "0|$r|$d" >> "$O/out/decoder_calls.txt"; return $r; }
score() { local ds=$1 k=$2 s=$3 n d o; n=$(grp $ds)_s$s
  if [ "$k" = curdec ]; then d=$(curd $ds $s) || return 1; dec0 $ds $s "$d" $O/out/hs0/CURRENT/decoding; return $?; fi
  d=$(rdir $(tag $ds $s)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/PCR/$k; mkdir -p $o
  if [ "$k" = decoding ]; then dec0 $ds $s "$d" "$o"; return $?; fi
  [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f tag ptag ep grp rdir curd cfg score dec0; export PY R RR C O ENVR TD
rc=0
case ${1:-} in
preflight)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  [ -s $TD/stagePCT/out/smoke_ok.json ] || { echo "the PCT smoke record is missing"; exit 1; }
  [ -s $O/refs.json ] || { echo "reference manifest missing"; exit 1; }
  [ ! -e $ST ] || { echo "$ST already exists"; exit 1; }
  [ "$(ls -d $RR/*PCT0* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCR run dir already exists"; exit 1; }
  [ ! -e $O/out/cells.txt ] || { echo "earlier stagePCR output exists"; exit 1; }
  pgrep -f "stagePCR/monitor_pcr.sh" > /dev/null || { echo "monitor not running"; exit 1; }
  floorm 4120 preflight || exit 1
  fd=$(( $(df -k --output=avail /data | tail -1) / 1024 )); [ "$fd" -ge 5000 ] || { echo "/data free $fd MiB < 5000"; exit 1; }
  gpufree "${G[@]}" || exit 1
  [ "$(date '+%Y%m%d%H%M')" -le 202611061230 ] || { echo "past the latest start 2026-11-06 12:30 KST"; exit 1; }
  echo "preflight ok: GPUs ${G[*]}; /home free $(( $(df -k --output=avail /home | tail -1) / 1024 )) MiB; /data free $fd MiB";;
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  floorm 4100 launch || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  note "launching 6 cells (seeds 43, 44) on GPUs ${G[*]}"
  i=0; pids=()
  for s in 43 44; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $s) $tmo & pids+=($!); i=$((i + 1)); done; done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcr.py --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then floorm 4100 scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$O/jobs_pcr.txt; : > $J
    for s in 43 44; do for ds in coco nus flickr25k; do for k in mideval decoding near collision curdec; do echo "$ds $k $s" >> $J; done; done; done
    xargs -P 12 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
    for k in mideval decoding near collision; do n=0; for s in 43 44; do for ds in coco nus flickr25k; do [ -s $O/out/PCR/$k/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 6"; [ $n -eq 6 ] || rc=1; done
    n=0; for s in 43 44; do for ds in coco nus flickr25k; do [ -s $O/out/hs0/CURRENT/decoding/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done; echo "CURRENT decoder hash 0: $n of 6"; [ $n -eq 6 ] || rc=1
    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 12)"; [ "$n" -eq 12 ] || rc=1
  fi
  if [ $rc -eq 0 ]; then floorm 4100 summary || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcr.py || rc=1; fi
  note "runner finished rc=$rc; summary (if rc 0): stagePCR/SUMMARY_PCR.md; log /data/yschoi/gdna_p3exec_authority/runs/pcr_cells.log";;
*) echo "usage: run_pcr.sh preflight \"<6 gpus>\" | all \"<6 gpus>\""; exit 2;;
esac
echo "run_pcr ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
