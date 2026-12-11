#!/usr/bin/env bash
# RO / TSOT validation scoring runner (PREPARED; runs only after supervision review of this exact package). One invocation = the one
# attempt; no automatic retry. No training, CPU only. Adapted from stageT2CT/score/run_t2score.sh (diff run_roscore_vs_run_t2score.diff):
# the SAME extraction / compat / verify / paired-scoring / near command lines (timeout, env, thread count 8); the changes are
# (1) six streams, one per (dataset, base) -- CURB = CURB, CURBRO, CURBTSOT; CPDXB = CPDXB, CPDXBRO, CPDXBTSOT -- each comparing the two
# arms with their OWN base only; (2) each stream first re-extracts its base at P and L = the existing-base reproduction control (arrays
# bitwise = the T2CT stored code, legacy mAP@R = the stored compat value within 1e-9; --expect to compat and the base_repro_gate in
# verify); a failed control stops that stream before any arm extraction (exit 30 of the stream; its base has no verdict = NOT
# ESTABLISHED); (3) after each paired scoring, t2_near.py (copied unchanged) and ro_primary.py (primary + code-based guards); (4) ro_mech.py
# on the base and both arms at P and L (descriptive, CPU); (5) one ro_table.py per (base, dataset, endpoint) and one ro_verdict.py per base
# (only when its three streams ended 0); D-a, early endpoints, seeds 43 / 44 and the CTRL entries of T2CT are not part of this package.
#   preflight  manifest sha placeholder filled; PINS_ROSCORE.txt all match; manifest sha = fixed value; out/ absent; STATIC identity of
#              EVERY entry (ro_check static) -> any mismatch stops here with zero extractions (rc 5)
#   six streams in parallel, each sequential: base controls (P, L) -> arm extractions (RO, TSOT at P, L: entry check -> extraction ->
#     compat -> verify gate) -> per endpoint and arm: sr_score --baseline <base> -> t2_near -> ro_primary -> ro_mech on its 6 checkpoints
#     -> ro_table per endpoint
#   after all streams end: ro_verdict.py for each base whose three streams ended 0; post-run pins; output caps after completion
#     (outputs kept on failure): SR 1 GiB = out/codes + out/verify + out/score + out/near + out/primary + RO_TABLE_* + table_*.log (rc 17);
#     mechanism 300 MiB = out/mech (rc 18); overall out/ 1.5 GiB (rc 19, in addition, never instead)
# Every command has its own timeout (inside the outer one). Environment of every model call = the SR runners' (GDNA_NUM_SEMANTIC_PARTS=5, CPU, HF / transformers offline, -u PYTHONPATH -u POSTBIO_DUMP).
# Exit: 0 ok; 2 setup (stream: also a failed or non-exact stream list -> nothing extracted); 3 pins; 4 output exists; 5 identity; 12 post pins; 16 verdict; 17 SR cap; 18 mechanism cap; 19 overall cap;
#       (after the streams the first failing of: 12, 20, 17 / 18 / 19, 16 is the exit code; every message is logged)
#       20 a stream failed (its own log names the step; its base has no verdict). Stream codes (in stream_<ds>_<base>.log and the rc
#       lines): 2 setup, 5 identity, 10 extraction, 11 arm compat, 12 arm verify gate, 13 scoring, 14 table, 21 near, 22 primary,
#       23 mechanism, 30 base reproduction control failed (compat --expect or verify gate) = that base NOT ESTABLISHED
set -u
R=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
CAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/tcx_output_cap.py
EMB=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCS/out/caption_emb_mpnet.npz
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$R/PINS_ROSCORE.txt
PINSJ=$R/PINS_ROSCORE.json
MAN=$R/ro_manifest.json
MAN_SHA=e6bb82f01314513bfd4f74016a401f0453e136440078a3551c26dad895aae0a9
OUT=$R/out
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$TD" || exit 2
[ "$MAN_SHA" != "@MAN_SHA""@" ] || { echo "[roscore] manifest sha placeholder not filled"; exit 2; }
timeout 1800 sha256sum -c --quiet "$PINS" || { echo "[roscore] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[roscore] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[roscore] $OUT exists; runs once"; exit 4; }
timeout 1800 "$PY" -I "$R/ro_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[roscore] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[roscore] preflight ok; start $(date '+%F %T %Z')"

entries() {   # entries <ds> <base> <BASE|ARMS> : tab-separated manifest rows of this stream, manifest order
  timeout 120 "$PY" -I - "$MAN" "$1" "$2" "$3" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["base"] != sys.argv[3] or (e["arm_type"] == "BASE") != (sys.argv[4] == "BASE"):
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "base_repro_gate" else "-"
    fx = e["flags_expected"]
    rd = fx.get("free_router_readout") or "shared"
    ts = "1" if fx.get("routing_sparse_ot_teacher_only") == "True" else "0"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["arm_type"], e["seed"], e["epoch"], e["epoch_dir"], e["out_npz"],
                                     e["timeout_s"], e["threads"], exp, rd, ts, e["mech_out"])))
EOF
}

check_lists() {   # check_lists <ds> <base> <BASE rows> <ARMS rows> <endpoints> : exactly the stream's fixed lists, else nonzero
  # (audit_RO_TSOT_score_package_20261203: every list is materialised with its exit status checked, then checked here BEFORE any loop)
  local ds=$1 base=$2 brows=$3 arows=$4 eps=$5 P EP at wantb wanta gotb gota
  case $ds in coco) P=44 ;; nus|flickr) P=9 ;; *) echo "[roscore] list check: unknown dataset $ds"; return 2 ;; esac
  [ "$eps" = "$P 59" ] || { echo "[roscore] list check: $ds endpoints '$eps' != '$P 59'"; return 2; }
  wantb=""; wanta=""
  for EP in $P 59; do
    wantb+="14 $(printf '%s_%s_s42_e%03d' "$base" "$ds" "$EP") $EP $base BASE"$'\n'
    for at in RO TSOT; do wanta+="14 $(printf '%s%s_%s_s42_e%03d' "$base" "$at" "$ds" "$EP") $EP $base$at $at"$'\n'; done
  done
  gotb=$(printf '%s\n' "$brows" | awk -F'\t' '{print NF, $2, $6, $3, $4}')$'\n'
  gota=$(printf '%s\n' "$arows" | awk -F'\t' '{print NF, $2, $6, $3, $4}')$'\n'
  [ "$gotb" = "$wantb" ] || { echo "[roscore] list check: $ds $base BASE rows are not exactly the 2 expected (P, L); nothing extracted"; return 2; }
  [ "$gota" = "$wanta" ] || { echo "[roscore] list check: $ds $base ARMS rows are not exactly the 4 expected; nothing extracted"; return 2; }
  return 0
}

extract_one() {   # extract_one <i> <name> <arm> <arm_type> <seed> <epoch> <epoch_dir> <out> <timeout> <threads> <expect>
  local i=$1 name=$2 arm=$3 at=$4 seed=$5 ep=$6 epd=$7 out=$8 tmo=$9 thr=${10} exp=${11} stem rc E3 XP
  stem=${out%.npz}; E3=$(printf 'e%03d' "$ep")
  mkdir -p "$(dirname "$out")" "$OUT/verify/$ds/$E3" || return 2
  timeout 600 "$PY" -I "$R/ro_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[roscore] identity check failed before $name"; return 5; }
  echo "[roscore] $ds $base $name extract $(date '+%H:%M:%S')"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \
    "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
  rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] extraction failed rc=$rc ($name); log $stem.log"; return 10; }
  if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
  env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \
    --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$at" = "BASE" ]; then echo "[roscore] BASE REPRODUCTION CONTROL FAILED at compat rc=$rc ($name): $base NOT ESTABLISHED"; return 30; fi
    echo "[roscore] compat failed rc=$rc ($name)"; return 11
  fi
  timeout 600 "$PY" -I "$R/ro_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
    "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$at" = "BASE" ]; then echo "[roscore] BASE REPRODUCTION CONTROL FAILED at verify ($name): $base NOT ESTABLISHED"; return 30; fi
    echo "[roscore] verify gate FAILED ($name)"; return 12
  fi
  echo "[roscore] $ds $base $name gate pass $(date '+%H:%M:%S')"
  return 0
}

stream() {   # stream <ds> <base>
  local ds=$1 base=$2 EP E3 i name arm at seed ep epd out tmo thr exp rd ts mo rc sd nd pd stem brows arows eps rows
  # 0. materialise the stream's lists, each with its exit status checked, and check them exactly (2 BASE rows P, L; 4 ARMS rows;
  #    endpoints P L) before ANY loop; every loop below reuses these checked lists
  brows=$(entries "$ds" "$base" BASE) || { echo "[roscore] $ds $base BASE list command failed (rc $?); nothing extracted"; return 2; }
  arows=$(entries "$ds" "$base" ARMS) || { echo "[roscore] $ds $base ARMS list command failed (rc $?); nothing extracted"; return 2; }
  eps=$(timeout 120 "$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds") || { echo "[roscore] $ds endpoint list command failed (rc $?); nothing extracted"; return 2; }
  check_lists "$ds" "$base" "$brows" "$arows" "$eps" || return 2
  # 1. both base reproduction controls (P, L) must pass before the first arm extraction; 2. arm extractions (manifest order)
  while IFS=$'\t' read -r -u 3 i name arm at seed ep epd out tmo thr exp rd ts mo; do
    extract_one "$i" "$name" "$arm" "$at" "$seed" "$ep" "$epd" "$out" "$tmo" "$thr" "$exp"; rc=$?
    [ "$rc" -eq 0 ] || return "$rc"
  done 3<<< "$brows"
  while IFS=$'\t' read -r -u 3 i name arm at seed ep epd out tmo thr exp rd ts mo; do
    extract_one "$i" "$name" "$arm" "$at" "$seed" "$ep" "$epd" "$out" "$tmo" "$thr" "$exp"; rc=$?
    [ "$rc" -eq 0 ] || return "$rc"
  done 3<<< "$arows"
  # 3. per endpoint and arm: paired SR scoring vs the own base -> near -> primary + code-based guards
  for EP in $eps; do
    E3=$(printf 'e%03d' "$EP")
    sd="$OUT/score/$base/$ds/$E3"; nd="$OUT/near/$base/$ds/$E3"; pd="$OUT/primary/$base/$ds/$E3"
    mkdir -p "$sd" "$nd" "$pd" || return 2
    for at in RO TSOT; do
      arm=$base$at; stem="${ds}_${arm}_vs_${base}_s42"
      [ -s "$OUT/codes/$ds/$E3/${arm}_${ds}_s42.npz" ] && [ -s "$OUT/codes/$ds/$E3/${base}_${ds}_s42.npz" ] || { echo "[roscore] $ds $E3 $arm codes missing"; return 13; }
      timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
        --dataset "$ds" --codes "${arm}_s42=$OUT/codes/$ds/$E3/${arm}_${ds}_s42.npz" --codes "${base}_s42=$OUT/codes/$ds/$E3/${base}_${ds}_s42.npz" \
        --baseline "${base}_s42" --out "$sd/$stem.json" > "$sd/$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] scoring stopped at $ds $base $E3 $arm (rc $rc)"; return 13; }
      timeout --kill-after=60 1200 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I "$R/t2_near.py" --dataset "$ds" \
        --t2 "${arm}_s42=$OUT/codes/$ds/$E3/${arm}_${ds}_s42.npz" --base "${base}_s42=$OUT/codes/$ds/$E3/${base}_${ds}_s42.npz" \
        --score "$sd/$stem.json" --out "$nd/${stem}_near.json" > "$nd/${stem}_near.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] near record failed at $ds $base $E3 $arm (rc $rc)"; return 21; }
      timeout --kill-after=60 1800 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$R/ro_primary.py" \
        --dataset "$ds" --arm "${arm}_s42=$OUT/codes/$ds/$E3/${arm}_${ds}_s42.npz" --base "${base}_s42=$OUT/codes/$ds/$E3/${base}_${ds}_s42.npz" \
        --emb "$EMB" --out "$pd/${stem}_primary.json" > "$pd/${stem}_primary.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] primary failed at $ds $base $E3 $arm (rc $rc)"; return 22; }
      echo "[roscore] $ds $base $E3 $arm scored $(date '+%H:%M:%S')"
    done
  done
  # 4. mechanism readouts (descriptive) on the base and both arms at P and L
  for rows in "$brows" "$arows"; do
    while IFS=$'\t' read -r -u 3 i name arm at seed ep epd out tmo thr exp rd ts mo; do
      mkdir -p "$(dirname "$mo")" || return 2
      timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 "$PY" -I "$R/ro_mech.py" \
        --ckpt_dir "$epd" --expect_readout "$rd" --expect_tsot "$ts" --out "$mo" > "${mo%.json}.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] mechanism failed ($name, rc $rc)"; return 23; }
      echo "[roscore] $ds $base $name mechanism done $(date '+%H:%M:%S')"
    done 3<<< "$rows"
  done
  # 5. one table per endpoint
  for EP in $eps; do
    E3=$(printf 'e%03d' "$EP")
    timeout 600 "$PY" -I "$R/ro_table.py" --dataset "$ds" --epoch "$EP" --base "$base" --score_dir "$OUT/score/$base/$ds/$E3" --near_dir "$OUT/near/$base/$ds/$E3" \
      --primary_dir "$OUT/primary/$base/$ds/$E3" --verify_dir "$OUT/verify/$ds/$E3" --mech_dir "$OUT/mech/$ds/$E3" \
      --out "$OUT/RO_TABLE_${base}_${ds}_$E3.md" > "$OUT/table_${base}_${ds}_$E3.log" 2>&1 || { echo "[roscore] table $base $ds $E3 failed"; return 14; }
    echo "[roscore] $ds $base $E3 table done $(date '+%F %T')"
  done
  return 0
}

pids=(); names=()
for ds in coco nus flickr; do for base in CURB CPDXB; do stream $ds $base > "$OUT/stream_${ds}_$base.log" 2>&1 & pids+=($!); names+=("${ds}_$base"); done; done
src=0; fail_CURB=0; fail_CPDXB=0; i=0
for p in "${pids[@]}"; do wait "$p"; r=$?; echo "[roscore] stream ${names[$i]} rc=$r"
  if [ "$r" -ne 0 ]; then src=20; case ${names[$i]} in *_CURB) fail_CURB=1 ;; *_CPDXB) fail_CPDXB=1 ;; esac; fi; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[roscore\]' | tail -40
# a base's verdict needs only its own three streams; a failed stream (including a failed base reproduction control) never yields a
# verdict for its base (NOT ESTABLISHED), and the run still exits 20
vrc=0
for base in CURB CPDXB; do
  eval "f=\$fail_$base"
  if [ "$f" -eq 0 ]; then
    timeout 600 "$PY" -I "$R/ro_verdict.py" --tables "$OUT" --base "$base" --out "$OUT/RO_VERDICT_$base.json" > "$OUT/verdict_$base.log" 2>&1 \
      || { echo "[roscore] verdict $base failed"; vrc=16; }
  else echo "[roscore] a $base stream failed: no $base verdict (NOT ESTABLISHED)"; fi
done
timeout 1800 sha256sum -c --quiet "$PINS"; PRC=$?
echo "[roscore] post-run pins rc=$PRC"
mkdir -p "$OUT/caps" || exit 2
SRF=(); for f in "$OUT"/RO_TABLE_*.md "$OUT"/RO_TABLE_*.json "$OUT"/table_*.log; do [ -e "$f" ] && SRF+=(--file "$f"); done
timeout 600 "$PY" -I "$CAP" --cap 1073741824 --out "$OUT/caps/sr.json" --dir "$OUT/codes" --dir "$OUT/verify" --dir "$OUT/score" --dir "$OUT/near" \
  --dir "$OUT/primary" "${SRF[@]}" || { echo "[roscore] SR output over 1 GiB or missing (kept)"; CAPRC=17; }
timeout 600 "$PY" -I "$CAP" --cap 314572800 --out "$OUT/caps/mech.json" --dir "$OUT/mech" || { echo "[roscore] mechanism output over 300 MiB or missing (kept)"; CAPRC=${CAPRC:-18}; }
USED=$(timeout 600 du -sb "$OUT" | cut -f1); echo "[roscore] output bytes $USED"
[ "$USED" -le 1610612736 ] || { echo "[roscore] overall output over 1.5 GiB (kept)"; CAPRC=${CAPRC:-19}; }
[ $PRC -eq 0 ] || exit 12
[ $src -eq 0 ] || { echo "[roscore] at least one stream failed (its base has no verdict)"; exit 20; }
[ -z "${CAPRC:-}" ] || exit "$CAPRC"
[ $vrc -eq 0 ] || exit 16
echo "[roscore] all done $(date '+%F %T %Z')"
exit 0
