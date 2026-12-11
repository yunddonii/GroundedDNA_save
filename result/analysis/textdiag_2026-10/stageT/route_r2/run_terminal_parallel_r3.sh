#!/usr/bin/env bash
# Terminal evaluation r3 = r2 (run_terminal_coco_r2.sh, unchanged) + parallel execution only (AMENDMENT_PARALLEL_ENCODE_20261108.md).
# PREPARED, NOT RUN. Same encode script and per-run arguments, same final code layout, same scorer (the r2 runner's own `score` phase is
# called unchanged), same R2 argv (read from official_evaluation_ready_inputs_20261106.json). What changes:
#   1. the source cache files are read once, sequentially, into the page cache before encoding (bytes only, nothing parsed);
#   2. one run per encode process, one process per idle GPU, six at once (limit-64 path check, then full); each process writes its own
#      out_dir, and after all six succeed each run's code dir is renamed into the r2 code dir, so `score` finds exactly the r2 layout;
#   3. the two R2 terminal_compare commands run concurrently on CPU, alongside the COCO encode.
# Revision 2 (supervision r3_fix_request_20261108): every phase finishes pins and its whole preflight before its first official child,
# and `all` finishes the COCO, R2 and score preflights before it forks R2; the score phase runs under timeout -k; existing COCO score
# outputs are refused; /home reserve 4100 MiB as in r2. Preflight reads no official data (paths, existence, INPUTS JSON, GPUs, disk).
# Phases: pins | plan | encode6 | r2 | score | all. Each official phase refuses without its approval line(s); the runner never writes an
# approval file. Every child has a timeout; the runner exits non-zero if any child fails; nothing is retried or overwritten.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd /home/yschoi/gdna_textdiag || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; ST=$TD/stageT; R2D=$ST/route_r2; R2RUN=$R2D/run_terminal_coco_r2.sh
SUP=/home/yschoi/GroundedDNA/docs/research_supervision_20261031
PLAN=$SUP/terminal_evaluation_plan_20261102.txt; INPUTS=$SUP/official_evaluation_ready_inputs_20261106.json
AMEND2=$R2D/AMENDMENT_TERMINAL_STORAGE_20261105.md; AMEND3=$R2D/AMENDMENT_PARALLEL_ENCODE_20261108.md; PINS3=$R2D/TERMINAL_PINS_r3.txt
ROUTE=/data/yschoi/gdna_terminal_route; R=$ROUTE/result; OUT=$ROUTE/codes_terminal_coco
PAR=$ROUTE/codes_terminal_coco_r3_parts; L64=$ROUTE/codes_terminal_coco_limit64_r3
CGF=$ST/out/test_terminal_coco_gf.json; CCMP=$ST/out/terminal_compare_coco.json      # the two outputs of the r2 score phase
SRC=/data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens
WARM="visual_tokens.f16.npy visual_tokens_aug0.f16.npy visual_tokens_aug1.f16.npy text_tokens.f16.npy text_token_mask.bool.npy text_part.f16.npy visual_global.f16.npy visual_global_aug0.f16.npy visual_global_aug1.f16.npy has_text.bool.npy"
ON=td1_coco_V6c1fK64apG0PSLT10W15RF; OFF=td1_coco_S2cK64G0OFFW15RF
LOGD=$ST/r3_logs
KA=120; SCORE_TO=10800             # kill-after grace (s) for every child; bound (s) on the whole r2 score phase (GF scorer + COCO compare)
x() { "$@"; }                      # every side effect goes through x; the gate tests run a scratch copy in which x only prints
sha() { sha256sum "$1" | cut -d' ' -f1; }
need() { [ -n "${APPROVAL_FILE:-}" ] && [ -f "$APPROVAL_FILE" ] && grep -qxF "$1" "$APPROVAL_FILE" || { echo "refusing $2: no line '$1' in APPROVAL_FILE"; exit 3; }; }
L_OFF="approve official_access plan=$(sha $PLAN) amendment=$(sha $AMEND2)"     # the r2 line; the r2 runner's score phase checks it again
L_PAR="approve parallel_encode plan=$(sha $PLAN) amendment=$(sha $AMEND3)"
L_R2="approve r2 inputs=$(sha $INPUTS)"
pins() { bash $R2RUN pins || exit 1; sha256sum -c --quiet $PINS3 || { echo "r3 pin broken"; exit 1; }; echo "pins hold: r2 set + r3"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
rundir() { local M; mapfile -t M < <(ls -d $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null)
  [ ${#M[@]} -eq 1 ] || { echo "rundir $1: ${#M[@]} matching run dirs (need exactly 1): ${M[*]}" >&2; return 1; }; echo "${M[0]}/epoch_ckpt/e044"; }
cname() { echo "$(basename $(dirname $(dirname $1)))__e044"; }      # the code dir name dense_test_codes.py gives a run (r2 layout)
runs6() { local t s e; for t in $ON $OFF; do for s in 42 43 44; do e=$(rundir ${t}_N44_s$s) || return 1; echo "$t $s $e"; done; done; }
waitall() { local rc=0 p; for p in "$@"; do wait $p || rc=1; done; return $rc; }
home_ok() { local hk; hk=$(df -k --output=avail /home | tail -1); [ "$hk" -ge $((4100 * 1024)) ] || { echo "disk guard: /home below the 4100 MiB reserve (logs go there)"; exit 1; }; }
coco_out_absent() { local f; for f in $CGF $CCMP; do [ -e $f ] && { echo "refusing: COCO score output $f exists (no overwrite)"; exit 1; }; done; return 0; }
r2argv() { env -u PYTHONPATH $PY -c 'import json,sys; [print(a, end="\0") for r in json.load(open(sys.argv[1]))["R2"] if r["dataset"] == sys.argv[2] for a in r["command_argv"]]' $INPUTS $1; }
pre_coco() {    # sets RS (arm seed e044, in INPUTS order) and G (idle GPUs); no child, no official data
  mapfile -t RS < <(runs6); [ ${#RS[@]} -eq 6 ] || { echo "need 6 refit e044 dirs (found ${#RS[@]})"; exit 1; }
  mapfile -t IN < <(env -u PYTHONPATH $PY -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["coco_e044_inputs"]))' $INPUTS)
  [ ${#IN[@]} -eq 6 ] || { echo "INPUTS lists ${#IN[@]} COCO e044 inputs (need 6)"; exit 1; }
  local i; for i in 0 1 2 3 4 5; do set -- ${RS[$i]}; [ "$3" = "${IN[$i]}" ] || { echo "refusing: refit path $3 differs from INPUTS ${IN[$i]}"; exit 1; }; done
  mapfile -t G < <(freeg); [ ${#G[@]} -ge 6 ] || { echo "6 idle GPUs needed (found ${#G[@]})"; exit 1; }
  for d in $OUT $PAR $L64; do [ -e $d ] && { echo "refusing: $d already exists (no overwrite)"; exit 1; }; done
  coco_out_absent
  ma=$(awk '/MemAvailable/ {print $2}' /proc/meminfo); [ "$ma" -ge $((200 * 1024 * 1024)) ] || { echo "memory guard: MemAvailable < 200 GiB (126 GiB cache + ~30 GiB prefetch + 6 processes)"; exit 1; }
  fk=$(df -k --output=avail $ROUTE | tail -1); [ "$fk" -ge $((50 * 1024 * 1024)) ] || { echo "disk guard: < 50 GiB free on the route"; exit 1; }
  home_ok; }
pre_r2() {      # sets AN / AF (the two R2 argv); both outputs are checked before any child starts
  mapfile -d '' -t AN < <(r2argv NUSWIDE); mapfile -d '' -t AF < <(r2argv Flickr25k)
  [ ${#AN[@]} -gt 10 ] && [ ${#AF[@]} -gt 10 ] || { echo "R2 argv not found in $INPUTS"; exit 1; }
  [ "${AN[-2]}" = --out ] && [ "${AF[-2]}" = --out ] || { echo "R2 argv does not end with --out <path>"; exit 1; }
  local o; for o in "${AN[-1]}" "${AF[-1]}"; do [ -e "$o" ] && { echo "refusing R2: $o exists (no overwrite)"; exit 1; }; done
  home_ok; }
encode_run() {  # needs pre_coco in this shell
  x mkdir -p $LOGD $PAR $L64
  echo "[r3] $(date '+%F %T') warm: sequential read of the source cache into the page cache"
  for f in $WARM; do x timeout -k $KA 3600 dd if=$SRC/$f of=/dev/null bs=64M status=none || { echo "warm failed: $f"; exit 1; }; done
  x fincore $(for f in $WARM; do echo $SRC/$f; done)
  EV="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
  echo "[r3] $(date '+%F %T') limit-64 path check: 6 processes, one run each"; pids=(); i=0
  for l in "${RS[@]}"; do set -- $l; x $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA 1800 $PY $ST/dense_test_codes.py --mode encode --workers 16 \
      --runs $3 --out_dir $L64/${1}_s$2 --limit 64 > $LOGD/limit64_${1}_s$2.log 2>&1 & pids+=($!); i=$((i + 1)); done
  waitall "${pids[@]}" || { echo "limit-64 path check failed (logs $LOGD/limit64_*)"; exit 1; }
  for l in "${RS[@]}"; do set -- $l; [ -s $L64/${1}_s$2/$(cname $3)/extract_db.npz ] || { echo "limit-64 codes missing for ${1}_s$2"; exit 1; }; done
  echo "[r3] $(date '+%F %T') full encode: 6 processes, one run each"; pids=(); i=0
  for l in "${RS[@]}"; do set -- $l; x $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA 28800 $PY $ST/dense_test_codes.py --mode encode --workers 16 \
      --runs $3 --out_dir $PAR/${1}_s$2 > $LOGD/encode_${1}_s$2.log 2>&1 & pids+=($!); echo "  ${1}_s$2 -> GPU ${G[$i]} pid $!"; i=$((i + 1)); done
  waitall "${pids[@]}" || { echo "full encode failed (logs $LOGD/encode_*)"; exit 1; }
  for l in "${RS[@]}"; do set -- $l; for sp in query db; do [ -s $PAR/${1}_s$2/$(cname $3)/extract_$sp.npz ] || { echo "missing $sp codes for ${1}_s$2"; exit 1; }; done; done
  x mkdir -p $OUT; for l in "${RS[@]}"; do set -- $l; x mv $PAR/${1}_s$2/$(cname $3) $OUT/ || exit 1; done
  n=$(ls $OUT/*__e044/extract_db.npz 2>/dev/null | wc -l); echo "[r3] $(date '+%F %T') DB code files: $n of 6"; [ $n -eq 6 ] || exit 1; }
r2_run() {      # needs pre_r2 in this shell
  local pids=()
  x mkdir -p $LOGD
  x timeout -k $KA 7200 "${AN[@]}" > $LOGD/r2_NUSWIDE.log 2>&1 & pids+=($!)
  x timeout -k $KA 7200 "${AF[@]}" > $LOGD/r2_Flickr25k.log 2>&1 & pids+=($!)
  waitall "${pids[@]}" || { echo "an R2 comparison failed (logs $LOGD/r2_*)"; exit 1; }
  echo "[r3] $(date '+%F %T') R2: 2 of 2 comparisons rc 0"; }
score_run() { coco_out_absent; home_ok; x timeout -k $KA $SCORE_TO bash $R2RUN score; }
case ${1:-} in
pins) pins;;
plan) mapfile -t RS < <(runs6); printf '%s\n' "${RS[@]}"; echo "free GPUs: $(freeg | tr '\n' ' ')"; echo "needs lines:"; echo "  $L_OFF"; echo "  $L_PAR"; echo "  $L_R2";;
encode6) need "$L_OFF" encode6; need "$L_PAR" encode6; pins; pre_coco; encode_run;;
r2) need "$L_R2" r2; pins; pre_r2; r2_run;;
score) need "$L_OFF" score; pins; score_run;;
all)
  need "$L_OFF" all; need "$L_PAR" all; need "$L_R2" all
  pins; pre_coco; pre_r2                                   # all preflight (COCO, R2, score outputs) before the first official child
  echo "[r3] $(date '+%F %T') preflight complete: pins, 6 refit paths = INPUTS, GPUs ${G[*]:0:6}, memory/disk, no COCO or R2 output"
  ( r2_run ) > $LOGD.r2_phase.log 2>&1 & pr=$!
  ( encode_run ); re=$?
  if [ $re -eq 0 ]; then ( score_run ); rs=$?; else rs=1; echo "score not started: encode rc $re"; fi
  wait $pr; rr=$?; echo "[r3] $(date '+%F %T') encode rc $re, score rc $rs, r2 rc $rr (log $LOGD.r2_phase.log); nothing is retried"
  [ $re -eq 0 ] && [ $rs -eq 0 ] && [ $rr -eq 0 ];;
*) echo "usage: run_terminal_parallel_r3.sh pins|plan|encode6|r2|score|all"; exit 2;;
esac
