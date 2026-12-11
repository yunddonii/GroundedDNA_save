#!/usr/bin/env bash
# NOT lanes (2026-12-03; adapted from gdna_native_dev/native/run_native_lane.sh). Training only for the official 3-seed native table
# (DNA24-15 = bee2018, PRIMO-15 = bee2021; MSCOCO, NUSWIDE, Flickr25k; seeds 42 43 44). NO official test / database is constructed.
# One worker per GPU runs its cells in order; per cell:
#   stage 1   seed 43/44: the gdna_native_dev trainer (unmodified, the one that ran seed 42) with the sealed driver's stage-1 argv
#             (not_argv.py stage1 = run_native_dna_p0._training_command), then the frozen audit native_select_audit.py --seed S
#             (= the driver's _verify_selection; a smoke uses its short-grid path, is_estar false);
#             seed 42: not_reuse_check.py verify (today's stage 1, reuse record S42_REUSE_20261203.json; nothing retrained).
#   refit     the gdna_native_off_dev trainer with the driver's refit argv (epochs = eval_period = E*+1, val ratio 0, extract flags)
#             + --stop_before_test (not_argv.py refit); it returns after the final checkpoint, before any test / database dataset.
#   bind      not_bind_endpoint.py -> endpoints/<tag>.json (checkpoint sha, seed, epoch = E*, effective args, source identity).
#   imports   not_check_imports.py over every step's not_run_traced.py record (unlisted / changed / foreign module, an official-list or
#             /data open, a failed step -> rc 11).
# usage: run_not_lanes.sh ROOT SMOKE_EPOCHS|- EXEC_MANIFEST_SHA256 LANE [LANE...]
#   LANE = GPU=cell,cell,...   cell = method:Dataset:seed (bee2018|bee2021 : MSCOCO|NUSWIDE|Flickr25k : 42|43|44)
#   SMOKE_EPOCHS '-' = source horizon; N (multiple of 5) = labelled smoke (seed 42 refused; the endpoint is marked a smoke).
# env NOT_TIMEOUTS (required) "bee2018=<S1>/<RF> bee2021=<S1>/<RF>" e.g. "bee2018=130m/110m bee2021=170m/180m": per-step limits of
#   the stage-1 trainer and the refit trainer (set by plan_not_launch.py from measured step times, >= 3x); audit / reuse / bind 60m.
# Refusals before any cell: bad usage / spec (2), ROOT exists (6), executed-code manifest mismatch (7), a duplicate / unknown / busy GPU
#   or a duplicate cell (15), /home free < 22 GiB (16). Per cell rc: 3 no selection.json, 8 cell exists, 10 PRIMO predictor sha,
#   11 imports / official open, 12 reuse check, 13 bind, 14 argv build, 16 disk, 124 timeout / signal, else the child's rc.
# Exit: the first non-zero worker rc in LANE order (a worker returns its last non-zero cell rc); 7 if only the end manifest check fails.
# Status: ROOT/logs/run.status (start / end / per-worker rc), ROOT/logs/gpu<G>.status (per cell), ROOT/records/cells.jsonl.
set -uo pipefail
set -o noclobber
shopt -s nullglob
if [[ $# -lt 4 ]]; then echo "usage: run_not_lanes.sh ROOT SMOKE_EPOCHS|- EXEC_MANIFEST_SHA256 GPU=cell,... [...]" >&2; exit 2; fi
OUT=$1; SMOKE=$2; EXPECTED_MANIFEST_SHA=$3; shift 3
LANES=("$@")
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
NOT=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNOT
DEV=/home/yschoi/gdna_native_dev
OFFDEV=/home/yschoi/gdna_native_off_dev
MANIFEST="$NOT/NOT_EXEC_MANIFEST.json"
S42REC="$NOT/S42_REUSE_20261203.json"
ROOT_DS=/home/yschoi/GroundedDNA/dataset
PRED="$DEV/artifacts/primo_yield_predictor.npz"
PRED_SHA=a17d51f2d288472f5a4ddc7aefd81c4d4737f8ae2dd67ceb8bc064092a98133f
FLOOR_KIB=23068672
declare -A CACHE=(
  [Flickr25k]=/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f
  [NUSWIDE]=/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f
  [MSCOCO]=/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f
)
declare -A T_S1=() T_RF=()
TO_RE='^[1-9][0-9]*[mh]$'
for kv in ${NOT_TIMEOUTS:-}; do
  m=${kv%%=*}; v=${kv#*=}; s1=${v%%/*}; rf=${v#*/}
  [[ "$m" == bee2018 || "$m" == bee2021 ]] && [[ "$s1" =~ $TO_RE && "$rf" =~ $TO_RE ]] || { echo "bad NOT_TIMEOUTS entry: $kv" >&2; exit 2; }
  T_S1[$m]=$s1; T_RF[$m]=$rf
done
[[ -n "${T_S1[bee2018]:-}" && -n "${T_S1[bee2021]:-}" ]] || { echo "NOT_TIMEOUTS must set bee2018 and bee2021" >&2; exit 2; }
if [[ "$SMOKE" != "-" ]] && ! [[ "$SMOKE" =~ ^[0-9]+$ && $SMOKE -gt 0 && $((SMOKE % 5)) -eq 0 ]]; then
  echo "SMOKE_EPOCHS must be '-' or a positive multiple of 5: $SMOKE" >&2; exit 2
fi
[[ "$EXPECTED_MANIFEST_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "bad manifest sha" >&2; exit 2; }

# ---- lane specs: GPUs and cells (all checked before anything is created)
declare -A SEEN_GPU=() SEEN_CELL=()
GPUS=(); CELLSETS=()
for lane in "${LANES[@]}"; do
  g=${lane%%=*}; cs=${lane#*=}
  [[ "$lane" == *=* && "$g" =~ ^[0-9]+$ && -n "$cs" ]] || { echo "bad lane spec: $lane" >&2; exit 2; }
  [[ -z "${SEEN_GPU[$g]:-}" ]] || { echo "duplicate GPU $g" >&2; exit 15; }
  SEEN_GPU[$g]=1
  IFS=, read -ra cl <<< "$cs"
  for c in "${cl[@]}"; do
    IFS=: read -r m d s x <<< "$c"
    if [[ -n "${x:-}" || ! "$m" =~ ^bee20(18|21)$ || -z "${CACHE[${d:-none}]:-}" || ! "${s:-}" =~ ^4[234]$ ]]; then
      echo "bad cell spec: $c" >&2; exit 2; fi
    [[ "$SMOKE" == "-" || "$s" != 42 ]] || { echo "seed 42 cannot be a smoke (its refit is the real E*): $c" >&2; exit 2; }
    [[ -z "${SEEN_CELL[$c]:-}" ]] || { echo "duplicate cell $c" >&2; exit 15; }
    SEEN_CELL[$c]=1
  done
  GPUS+=("$g"); CELLSETS+=("$cs")
done
KNOWN=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null) || { echo "nvidia-smi failed" >&2; exit 15; }
APPS=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null) || { echo "nvidia-smi failed" >&2; exit 15; }
for g in "${GPUS[@]}"; do
  grep -qx "$g" <<< "$KNOWN" || { echo "unknown GPU $g (known: $(echo $KNOWN))" >&2; exit 15; }
  u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g" 2>/dev/null) && [[ -n "$u" ]] || { echo "GPU $g uuid query failed" >&2; exit 15; }
  if grep -q "$u" <<< "$APPS"; then echo "GPU $g is busy (a compute process holds it)" >&2; exit 15; fi
done
avail_kib() { df -k --output=avail /home | tail -1 | tr -d ' '; }
[[ $(avail_kib) -ge $FLOOR_KIB ]] || { echo "/home free $(avail_kib) KiB < 22 GiB" >&2; exit 16; }

if [[ -e "$OUT" ]]; then echo "root $OUT exists; refusing (results are never reused or overwritten)" >&2; exit 6; fi
mkdir -p -- "$(dirname -- "$OUT")" && mkdir -- "$OUT" && mkdir -- "$OUT/logs" "$OUT/cells" "$OUT/records" "$OUT/endpoints" \
  || { echo "cannot create $OUT exclusively" >&2; exit 6; }
RUNST="$OUT/logs/run.status"
stamp() { date '+%F %T %Z'; }
verify_manifest() {
  local label=$1 actual out rc
  actual=$(sha256sum -- "$MANIFEST" 2>/dev/null | cut -d' ' -f1)
  if [[ "$actual" != "$EXPECTED_MANIFEST_SHA" ]]; then
    echo "$(stamp) exec_manifest_${label}=MISMATCH manifest_sha256=${actual:-missing} expected=$EXPECTED_MANIFEST_SHA"; return 1; fi
  out=$("$PY" -B -I "$DEV/native/verify_exec_manifest.py" "$MANIFEST" 2>&1); rc=$?
  if [[ $rc -eq 0 ]]; then echo "$(stamp) exec_manifest_${label}=OK manifest_sha256=$actual $out"
  else echo "$(stamp) exec_manifest_${label}=MISMATCH manifest_sha256=$actual $out"; fi
  return $rc
}
echo "$(stamp) run start root=$OUT smoke=$SMOKE timeouts='${NOT_TIMEOUTS}' lanes: ${LANES[*]}" >> "$RUNST"
echo "$(stamp) label: training only (stage 1 + full-train refit stopped before test); no official test / database is read" >> "$RUNST"
if ! verify_manifest start >> "$RUNST"; then
  echo "$(stamp) refusing to start: executed-code manifest mismatch" >> "$RUNST"; echo "$(stamp) run done rc=7" >> "$RUNST"; exit 7
fi

worker() {  # GPU CELLS_CSV
  local GPU=$1 cells=$2 ST="$OUT/logs/gpu$1.status" CUR="" CHILD="" WRC=0
  local -a CL STARTED=()
  IFS=, read -ra CL <<< "$cells"
  wfinish() { local c s seen ns=(); for c in "${CL[@]}"; do seen=0; for s in "${STARTED[@]}"; do [[ "$s" == "$c" ]] && seen=1; done
      [[ $seen -eq 0 ]] && ns+=("$c"); done
    echo "$(stamp) not_started_cells=${ns[*]:-none}" >> "$ST"; echo "$(stamp) worker done rc=$WRC reason=$1" >> "$ST"; }
  wsignal() { if [[ -n "$CHILD" ]]; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
    [[ -n "$CUR" ]] && echo "$(stamp) $CUR rc=interrupted_$1" >> "$ST"; WRC=124; wfinish "signal_$1"; exit 124; }
  trap 'wsignal TERM' TERM; trap 'wsignal INT' INT; trap 'wsignal HUP' HUP
  step() {  # limit log cmd...   background + wait so a signal reaches the trap at once; returns the child's status
    local limit=$1 log=$2; shift 2
    [[ $(avail_kib) -ge $FLOOR_KIB ]] || { echo "$(stamp) disk floor" >> "$log"; return 16; }
    timeout "$limit" "$@" >> "$log" 2>&1 &
    CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=""; return $rc
  }
  echo "$(stamp) worker start gpu=$GPU cells=${cells}" >> "$ST"
  local c m d s ds tag cdir log imp rec ep rc E argv_rc
  local -a ARGV RARGV PA
  for c in "${CL[@]}"; do
    IFS=: read -r m d s <<< "$c"; ds=$(echo "$d" | tr 'A-Z' 'a-z'); tag="${m}_${ds}_s${s}"
    cdir="$OUT/cells/$tag"; log="$OUT/logs/$tag.log"; imp="$OUT/logs/$tag.trace"; rec="$OUT/records/${tag}_stage1.json"
    ep="$OUT/endpoints/$tag.json"; CUR=$c; STARTED+=("$c"); rc=0; E=""
    echo "$(stamp) $c start" >> "$ST"
    if [[ -e "$cdir" || -e "$log" || -e "$rec" || -e "$ep" ]]; then rc=8
    elif ! mkdir -- "$cdir" || ! : > "$log"; then rc=8
    elif [[ "$m" == bee2021 && "$(sha256sum -- "$PRED" | cut -d' ' -f1)" != "$PRED_SHA" ]]; then rc=10
    fi
    PA=(); [[ "$m" == bee2021 ]] && PA=(--primo-predictor-npz "$PRED")
    if [[ $rc -eq 0 && "$s" == 42 ]]; then
      cd "$NOT" || rc=2
      [[ $rc -eq 0 ]] && { step 60m "$log" env CUDA_VISIBLE_DEVICES="" GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" -B "$NOT/not_run_traced.py" "$imp.reuse.json" "$NOT/not_reuse_check.py" verify --record "$S42REC" --cell "$m:$d" --out "$rec"
        rc=$?; [[ $rc -eq 0 ]] || { [[ $rc -eq 124 ]] || rc=12; }; }
    elif [[ $rc -eq 0 ]]; then
      local sm=(); [[ "$SMOKE" != "-" ]] && sm=(--epochs "$SMOKE")
      mapfile -d '' ARGV < <(env GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 "$PY" -B -I "$NOT/not_argv.py" stage1 --method "$m" \
        --dataset "$d" --seed "$s" --out "$cdir/stage1" "${sm[@]}"; echo -n $? > "$cdir/.argv_rc")
      argv_rc=$(cat "$cdir/.argv_rc"); rm -f -- "$cdir/.argv_rc"
      if [[ "$argv_rc" != 0 || ${#ARGV[@]} -lt 3 || "${ARGV[1]}" != "$DEV/scripts/train_native_dna_baseline.py" ]]; then rc=14
      else
        echo "$(stamp) $c stage1 argv: ${ARGV[*]:1}" >> "$ST"
        cd "$DEV" || rc=2
        [[ $rc -eq 0 ]] && { step "${T_S1[$m]}" "$log" env CUDA_VISIBLE_DEVICES="$GPU" GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 \
          "$PY" -B "$NOT/not_run_traced.py" "$imp.train.json" "${ARGV[@]:1}"; rc=$?; }
        if [[ $rc -eq 0 ]]; then
          [[ -f "$cdir/stage1/selection.json" ]] || rc=3
        fi
        if [[ $rc -eq 0 ]]; then
          step 60m "$log" env CUDA_VISIBLE_DEVICES="" GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 \
            "$PY" -B "$NOT/not_run_traced.py" "$imp.audit.json" "$DEV/native/native_select_audit.py" --stage1-dir "$cdir/stage1" \
            --method "$m" --dataset "$d" --cache-dir "${CACHE[$d]}" --dataset-root "$ROOT_DS" --seed "$s" \
            --smoke-horizon "$SMOKE" "${PA[@]}" --out "$rec"
          rc=$?
        fi
      fi
    fi
    if [[ $rc -eq 0 ]]; then
      E=$("$PY" -B -I -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["audit"]["best_epoch_zero_based"]))' "$rec" 2>>"$log") || rc=12
    fi
    if [[ $rc -eq 0 ]]; then
      echo "$(stamp) $c E*=$E stage1_record=$rec" >> "$ST"
      mapfile -d '' RARGV < <(env GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 "$PY" -B -I "$NOT/not_argv.py" refit --method "$m" \
        --dataset "$d" --seed "$s" --estar "$E" --out "$cdir/refit"; echo -n $? > "$cdir/.argv_rc")
      argv_rc=$(cat "$cdir/.argv_rc"); rm -f -- "$cdir/.argv_rc"
      if [[ "$argv_rc" != 0 || ${#RARGV[@]} -lt 3 || "${RARGV[1]}" != "$OFFDEV/scripts/train_native_dna_baseline.py" \
            || "${RARGV[-1]}" != "--stop_before_test" ]]; then rc=14
      else
        echo "$(stamp) $c refit argv: ${RARGV[*]:1}" >> "$ST"
        cd "$OFFDEV" || rc=2
        [[ $rc -eq 0 ]] && { step "${T_RF[$m]}" "$log" env CUDA_VISIBLE_DEVICES="$GPU" GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 \
          "$PY" -B "$NOT/not_run_traced.py" "$imp.refit.json" "${RARGV[@]:1}"; rc=$?; }
      fi
    fi
    if [[ $rc -eq 0 ]]; then
      cd "$NOT" || rc=2
      [[ $rc -eq 0 ]] && { step 60m "$log" env CUDA_VISIBLE_DEVICES="" GDNA_NATIVE_DNA_BASES=15 PYTHONDONTWRITEBYTECODE=1 \
        "$PY" -B "$NOT/not_run_traced.py" "$imp.bind.json" "$NOT/not_bind_endpoint.py" --method "$m" --dataset "$d" --seed "$s" \
        --refit-dir "$cdir/refit" --stage1-record "$rec" --refit-trace "$imp.refit.json" --smoke "$SMOKE" --out "$ep"
        rc=$?; [[ $rc -eq 0 ]] || { [[ $rc -eq 124 ]] || rc=13; }; }
    fi
    if [[ $rc -eq 0 ]]; then
      local recs=("$imp".*.json) line
      if line=$("$PY" -B -I "$NOT/not_check_imports.py" "$MANIFEST" "${recs[@]}" 2>&1); then echo "$(stamp) $c $line" >> "$ST"
      else echo "$(stamp) $c $line" >> "$ST"; rc=11; fi
    fi
    printf '{"cell": "%s", "rc": %s, "estar": %s, "stage1_record": %s, "endpoint": %s}\n' "$c" "$rc" "${E:-null}" \
      "$( [[ -e "$rec" ]] && printf '"%s"' "$rec" || printf null)" "$( [[ -e "$ep" ]] && printf '"%s"' "$ep" || printf null)" \
      >> "$OUT/records/cells.jsonl"
    echo "$(stamp) $c rc=$rc" >> "$ST"
    [[ $rc -ne 0 ]] && WRC=$rc
    CUR=""
  done
  wfinish completed
  exit $WRC
}

declare -a WPIDS=()
on_signal() {
  local p; for p in "${WPIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for p in "${WPIDS[@]}"; do wait "$p" 2>/dev/null; done
  echo "$(stamp) run interrupted by $1" >> "$RUNST"; verify_manifest end >> "$RUNST"; echo "$(stamp) run done rc=124" >> "$RUNST"; exit 124
}
trap 'on_signal TERM' TERM; trap 'on_signal INT' INT; trap 'on_signal HUP' HUP
for i in "${!GPUS[@]}"; do
  worker "${GPUS[$i]}" "${CELLSETS[$i]}" &
  WPIDS+=($!)
  echo "$(stamp) worker gpu=${GPUS[$i]} pid=$! cells=${CELLSETS[$i]}" >> "$RUNST"
done
RC=0
for i in "${!WPIDS[@]}"; do
  wait "${WPIDS[$i]}"; w=$?
  echo "$(stamp) worker gpu=${GPUS[$i]} rc=$w" >> "$RUNST"
  [[ $RC -eq 0 && $w -ne 0 ]] && RC=$w
done
if ! verify_manifest end >> "$RUNST"; then
  echo "$(stamp) results=INELIGIBLE (executed-code manifest mismatch at the end)" >> "$RUNST"; [[ $RC -eq 0 ]] && RC=7
fi
echo "$(stamp) run done rc=$RC" >> "$RUNST"
exit $RC
