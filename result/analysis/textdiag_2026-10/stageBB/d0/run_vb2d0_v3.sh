#!/usr/bin/env bash
# (v3, 2026-11-27 17:4x, supervision review of 0f02e20a) a COPY of run_vb2d0_v2.sh (kept) with only: checker = check_vb2d0_v3.py
#   (preflight stop + exact completion check set), PINS = PINS_BB_VB2D0_v3.txt. Usage: run_vb2d0_v3.sh recover VB2D0 | cells VB2D0 "<3 gpus>"
# (v2, 2026-11-27, supervision fa18c088 F1 + F2) a COPY of run_vb2d0.sh (v1 stays unchanged and pinned) with only:
#   PINS = PINS_BB_VB2D0_v2.txt; checker = check_vb2d0_v2.py; the smoke mode REMOVED (the smoke ran once, rc 1; it is never rerun);
#   new mode "recover": pins v2 + the frozen RECOVERY_INPUTS list -> check_vb2d0_v2.py --recover-smoke (CPU, one attempt, on the PRESERVED
#   smoke outputs; writes only $REC) -> pins + inputs again; cells: smoke_ok_v2 only through --resolve-smoke-ok-v2, cells checked with
#   --check-cells-v2 (F1 args rule). Launch the recovery as tmux v8bb_VB2D0_recover.
#   run_vb2d0_v2.sh recover VB2D0
#   run_vb2d0_v2.sh cells VB2D0 "<3 gpus>"
# ---- v1 header ----
# Stage BB decay-0 contrast (2026-11-27; user order "1과 2 진행."; A05 section 5a): runner of arm VB2D0 = VB2 with suffix weight decay 0.
# A COPY of gdna_bb_dev/.../tools/run_vtb2.sh (itself a copy of the pinned stageBB/run_bb.sh; both stay unchanged) with only:
#   ARM fixed to VB2D0; O = stageBB/d0 (commands d0/cmds from gen_vb2d0.py, PINS d0/PINS_BB_VB2D0.txt, outputs d0/out); the checker
#   d0/check_vb2d0.py (check_bb.py + weight-decay-0 checks), with BB_OUT_ROOT=d0/out; the VTB2-only linkok gate removed (VB2D0 reads the
#   same _pfx10 caches as VB2 / FZ); cells: three DISTINCT real GPU indices, and smoke_ok accepted only through
#   check_vb2d0.py --resolve-smoke-ok (smoke_ok all PASS + the smoke tmux status rc=0 + the smoke command unchanged).
#   run_vb2d0.sh smoke VB2D0 GPU          one Flickr cell (epochs 0-1) + the five scorers -> --check-smoke -> out/VB2D0_smoke/smoke_ok.json
#   run_vb2d0.sh cells VB2D0 "<3 gpus>"   refuses without a resolved smoke_ok -> 3 cells -> --check-cells -> 15 scorers -> --check-scoring.
#   One pass, no retry. Launch the smoke as tmux session v8bb_VB2D0_smoke with GDNA_TMUX_STATE_DIR=$ST (below).
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageBB/d0
export BB_OUT_ROOT=$O/out
ST=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux; SMOKE_SESSION=v8bb_VB2D0_smoke
REC=$O/out_recovery_VB2D0_smoke_v2; INPUTS=$O/RECOVERY_INPUTS_VB2D0.txt
MODE=${1:-}; ARM=${2:-}; [[ "$ARM" =~ ^VB2D0$ ]] || { echo "usage: run_vb2d0_v2.sh recover VB2D0 | cells VB2D0 \"<3 gpus>\""; exit 2; }
OV=$O/out/$ARM; SO=$O/out/${ARM}_smoke; SMTAG=td1_flickr_V6fK64apG0PS${ARM}SMK_s42
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageBB %s: %s ===\n' "$now" "$ARM" "$1" >> $REPLY; printf '%s\n' "- $now: stageBB $ARM: $1" >> $STATE; }
floorm() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 ))
  [ "$fm" -ge 22528 ] || { echo "disk floor at $1: /home $fm MiB (>= 22528)"; return 1; }; }
# (v2, supervision 15:39 item 3) the copied gpufree() returned 0 when the compute-apps query FAILED (its grep then failed). Now both queries'
# output and rc are taken first, as in g1v15.sh: a failed or empty uuid query or a failed compute-apps query refuses; busy refuses.
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "nvidia-smi compute-apps query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") || { echo "nvidia-smi uuid query failed for GPU $g"; return 1; }
    [ -n "$u" ] || { echo "empty uuid for GPU $g"; return 1; }
    printf '%s\n' "$apps" | grep -qF "$u" && { echo "GPU $g busy"; return 1; }; done; return 0; }
pins() { ( cd $O && sha256sum -c --quiet PINS_BB_VB2D0_v3.txt ) || { echo "pins broken"; return 1; }; }
inputs() { sha256sum -c --quiet $INPUTS || { echo "recovery inputs changed"; return 1; }; }
tagof() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s$3;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s$3;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s$3;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f_pfx10; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object;;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f_pfx10; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f_pfx10; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;; esac; }
# cell <gpu> <tag> <timeout s> <log dir>
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $O/cmds/$t.cmd) || return 1
  [ "$(ls -d /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; echo "97|$t" >> $ld/cells.txt; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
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
    near) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    usage) if [ "$(basename "$(dirname "$d")")" = epoch_ckpt ]; then run=$(dirname "$(dirname "$d")"); ck=epoch_ckpt/$(basename "$d")/model_state_dict.pth; else run=$d; ck=model_state_dict.pth; fi
      timeout 1800 nice -n 10 $ENVR $PY $TD/stageV7/u2_usage.py --run "$run" --ckpt $ck --out $o/$n.json > $o/$n.log 2>&1;;
    *) echo "unknown kind $k"; return 2;;
  esac; }
# score <ds> <kind> <arm> <out root> <arm dir name>   (final epoch checkpoint of the seed-42 cell)
score() { local ds=$1 k=$2 a=$3 root=$4 nm=$5 d; d=$(rdir $(tagof $ds "$a" 42)) || return 1
  score_dir $ds $k $d/epoch_ckpt/$(ep $ds) $root/$nm/$k $(grp $ds)_s42 $root/decoder_calls.txt; }
export -f tagof ep grp rdir cfg score score_dir; export PY R C O OV SO ENVR TD ARM
CHK=$O/check_vb2d0_v3.py
rc=0
case $MODE in
recover)
  [ $# -eq 2 ] || { echo "usage: run_vb2d0_v2.sh recover VB2D0"; exit 2; }
  pins || exit 1; inputs || exit 1
  [ ! -e $REC ] || { echo "$REC exists; the recovery runs once"; exit 1; }
  echo "[recover] pins v2 + recovery inputs ok; start $(date '+%F %T %Z')"
  timeout --kill-after=60 1800 env -u PYTHONPATH -u POSTBIO_DUMP HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 GDNA_NUM_SEMANTIC_PARTS=5 nice -n 10 $PY $CHK --recover-smoke || rc=1
  pins || rc=1; inputs || rc=1;;
cells)
  read -ra G <<< "${3:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "GPU index query failed"; exit 2; }
  declare -A SEEN; for gg in "${G[@]}"; do [[ "$gg" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$gg" || { echo "not a GPU index: $gg"; exit 2; }
    [ -z "${SEEN[$gg]:-}" ] || { echo "GPU $gg given twice"; exit 2; }; SEEN[$gg]=1; done
  pins || exit 1; floorm launch || exit 1; gpufree "${G[@]}" || exit 1
  # (2026-11-25) the original smoke folder or, when it has none, the near-recovery folder bound by its RECOVERY_MANIFEST (resolve_smoke_ok.py)
  SOK=$(env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= $PY $CHK --resolve-smoke-ok-v2 $ST/$SMOKE_SESSION.status) || { echo "no usable smoke_ok_v2.json (refusal above)"; exit 1; }
  echo "smoke_ok used: $SOK"
  [ ! -e $OV ] || { echo "$OV exists; the cells run once"; exit 1; }
  mapfile -t TMO < <($PY -c "import json,sys; g=json.load(open(sys.argv[1]))['guards_s']; print(g['coco_T10W15']); print(g['nus_base']); print(g['flickr25k_base'])" $SOK)
  [ ${#TMO[@]} -eq 3 ] && [[ "${TMO[0]}" =~ ^[0-9]+$ && "${TMO[1]}" =~ ^[0-9]+$ && "${TMO[2]}" =~ ^[0-9]+$ ]] || { echo "no guards in smoke_ok.json"; exit 1; }
  mkdir -p $OV/run || exit 1
  note "launching 3 cells (COCO, NUS, Flickr; seed 42) on GPUs ${G[*]}; guards ${TMO[*]} s; smoke_ok $SOK"
  pids=(); i=0
  for ds in coco nus flickr25k; do
    cell ${G[$i]} $(tagof $ds $ARM 42) ${TMO[$i]} $OV/run & pids+=($!); i=$((i + 1))
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ $rc -eq 0 ]; then env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= $PY $CHK --check-cells-v2 $ARM || rc=1; fi
  if [ $rc -eq 0 ]; then floorm scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$OV/run/jobs.txt; : > $J
    for ds in coco nus flickr25k; do for k in mideval decoding near collision usage; do echo "$ds $k $ARM $O/out $ARM" >> $J; done; done
    xargs -P 15 -L 1 bash -c 'score "$0" "$1" "$2" "$3" "$4"' < $J > $OV/run/scoring.log 2>&1 || rc=1
    n=$(ls $OV/{mideval,decoding,near,collision,usage}/*_s42.json 2>/dev/null | wc -l); [ "$n" = 15 ] || { echo "scoring: $n of 15 outputs"; rc=1; }
  fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH CUDA_VISIBLE_DEVICES= $PY $CHK --check-scoring $ARM || rc=1; fi
  note "cells + scoring finished rc=$rc; cell statuses: $(tr '\n' ' ' < $OV/run/cells.txt 2>/dev/null); log ${GDNA_TMUX_STATE_DIR:-?}/v8bb_${ARM}_cells.log";;
*) echo "usage: run_vb2d0_v2.sh recover VB2D0 | cells VB2D0 \"<3 gpus>\" (the smoke mode is removed: the smoke ran once)"; exit 2;;
esac
echo "run_vb2d0_v3 $MODE $ARM rc=$rc $(date '+%F %T')"; exit "$rc"
