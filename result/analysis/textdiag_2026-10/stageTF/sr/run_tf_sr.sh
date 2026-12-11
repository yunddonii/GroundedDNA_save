#!/usr/bin/env bash
# TF SR scoring runner (PREREGISTRATION_TF.md sections 2.2 / 5). One invocation = the one attempt. No training, CPU only. Derived from
# stageTW/sr/run_tw_sr.sh (diff kept in run_tf_sr_vs_tw.diff): the SAME entry check / extraction / verify-gate / D-a command lines; the
# changes are (1) arms BU0 (stored_code_gate = the bridge to the stage-TW stored BU0 codes) then BU0TFS, BU0TFD in each (dataset,
# endpoint) stream; a failed bridge stops that stream; (2) SR contract v2.2: every scorer call (compat and scoring) goes through
# stageSR/sr_score_v22.py inside stageSR/v22_check/run_sandboxed.sh (official test / database files unreadable, network off), and each
# output's .contract.json sidecar is checked (tf_sr_check contract); (3) scoring = ONE call per (dataset, endpoint, seed) with the three
# codes and --baseline BU0_s<seed> (families FS / FD read from the same output); then the own-axis pair recount tf_pairs.py (also in the
# sandbox); no near record and no table (tf_results.py reads the outputs); (4) the manifest sha is read from PINS_TFSR.json
# (manifest_sha256) after PINS_TFSR.txt, which pins that JSON, verifies; (5) preflight also needs stageTF/out/cells/CELLS_OK.json pass and a
# sandbox probe (run_sandboxed.sh true -> rc 0); (6) caps SR 1 GiB, D-a 200 MiB, overall 2 GiB.
#   preflight  PINS_TFSR.txt all match; manifest sha = PINS_TFSR.json record; out/ absent; CELLS_OK pass; sandbox probe; STATIC identity of
#              EVERY entry (tf_sr_check static) -> any mismatch stops here with zero extractions (rc 5)
#   six streams in parallel (dataset x endpoint), each sequential: 9 entries (entry check -> extraction -> compat (v2.2, sandbox) ->
#     contract check -> verify gate) -> 3 scorings (v2.2, sandbox) each followed by its contract check and pair recount -> D-a for its 9 runs
#   after all streams end: post-run pins; output caps after completion (outputs kept on failure):
#     SR 1 GiB = out/codes + out/verify + out/score + out/pairs (rc 17); D-a 200 MiB = out/da (rc 18); overall out/ 2 GiB (rc 19, in addition)
# Environment of every model call = the SR runners' (GDNA_NUM_SEMANTIC_PARTS=5, CPU, HF / transformers offline, -u PYTHONPATH -u POSTBIO_DUMP).
# Exit: 0 ok; 2 setup; 3 pins; 4 output exists; 5 identity; 8 cells evidence missing; 9 sandbox probe failed; 12 post pins; 17 SR cap;
# 18 D-a cap; 19 overall cap; 20 a stream failed (its own log names the step: 10 extraction, 11 compat, 12 verify gate, 13 scoring,
# 15 D-a, 22 contract check, 23 pair recount)
set -u
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/sr
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
SAND=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/v22_check/run_sandboxed.sh
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
CAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/tcx_output_cap.py
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$B/PINS_TFSR.txt
PINSJ=$B/PINS_TFSR.json
MAN=$B/tf_sr_manifest.json
CELLS_OK=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/out/cells/CELLS_OK.json
OUT=$B/out
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
cd "$TD" || exit 2
sha256sum -c --quiet "$PINS" || { echo "[tfsr] pins broken"; exit 3; }
MAN_SHA=$("$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1]))["manifest_sha256"]; assert len(v) == 64; print(v)' "$PINSJ") \
  || { echo "[tfsr] no manifest sha in PINS_TFSR.json"; exit 2; }
"$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["pass"] is True and d["arms"] == ["BU0TFS", "BU0TFD"] and d["tf"] == "cells"' "$CELLS_OK" \
  || { echo "[tfsr] no passing BU0TFS / BU0TFD CELLS_OK.json"; exit 8; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[tfsr] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[tfsr] $OUT exists; runs once"; exit 4; }
timeout 120 "$SAND" true || { echo "[tfsr] sandbox probe failed"; exit 9; }
"$PY" -I "$B/tf_sr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[tfsr] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[tfsr] preflight ok; start $(date '+%F %T %Z')"

score3() {   # score3 <ds> <E3>: per seed one v2.2 scoring (3 codes, baseline BU0) -> contract check -> pair recount
  local ds=$1 E3=$2 s rc sd pd c3 o
  sd="$OUT/score/$ds/$E3"; pd="$OUT/pairs/$ds/$E3"
  mkdir -p "$sd" "$pd" || return 2
  for s in 42 43 44; do
    c3=()
    for arm in BU0TFS BU0TFD BU0; do
      [ -s "$OUT/codes/$ds/$E3/${arm}_${ds}_s$s.npz" ] || { echo "[tfsr] $ds $E3 s$s $arm code missing"; return 13; }
      c3+=("${arm}_s$s=$OUT/codes/$ds/$E3/${arm}_${ds}_s$s.npz")
    done
    o="$sd/${ds}_TF_vs_BU0_s$s.json"
    timeout --kill-after=60 2400 "$SAND" env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I -B "$S/sr_score_v22.py" \
      --dataset "$ds" --codes "${c3[0]}" --codes "${c3[1]}" --codes "${c3[2]}" --baseline "BU0_s$s" --out "$o" > "${o%.json}.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[tfsr] scoring stopped at $ds $E3 s$s (rc $rc)"; return 13; }
    "$PY" -I "$B/tf_sr_check.py" contract "$PINSJ" "$o" score "$ds" "BU0_s$s" "$OUT/verify/$ds/$E3/score_s${s}_contract.json" "${c3[@]}" >> "${o%.json}.log" 2>&1 \
      || { echo "[tfsr] contract check FAILED at $ds $E3 s$s scoring"; return 22; }
    timeout --kill-after=60 1800 "$SAND" env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I -B "$B/tf_pairs.py" --dataset "$ds" --score "$o" \
      --codes "${c3[0]}" --codes "${c3[1]}" --codes "${c3[2]}" --out "$pd/${ds}_pairs_s$s.json" > "$pd/${ds}_pairs_s$s.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[tfsr] pair recount failed at $ds $E3 s$s (rc $rc)"; return 23; }
  done
  echo "[tfsr] $ds $E3 scoring + pairs done $(date '+%F %T')"
  return 0
}

stream() {   # stream <ds> <EP>: BU0 (bridge) first, then BU0TFS, BU0TFD; scoring; then D-a for the 9 runs
  local ds=$1 EP=$2 E3 i name arm seed epd out tmo thr exp stem rc s
  E3=$(printf 'e%03d' $EP)
  mkdir -p "$OUT/codes/$ds/$E3" "$OUT/verify/$ds/$E3" || return 2
  while IFS=$'\t' read -r i name arm seed epd out tmo thr exp; do
    stem=${out%.npz}
    "$PY" -I "$B/tf_sr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[tfsr] identity check failed before $name"; return 5; }
    echo "[tfsr] $ds $E3 $name extract $(date '+%H:%M:%S')"
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \
      "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[tfsr] extraction failed rc=$rc ($name); log $stem.log"; return 10; }
    if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
    timeout --kill-after=60 1800 "$SAND" env -u PYTHONPATH OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" "$PY" -I -B "$S/sr_score_v22.py" \
      --dataset "$ds" --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[tfsr] compat failed rc=$rc ($name)"; return 11; }
    "$PY" -I "$B/tf_sr_check.py" contract "$PINSJ" "${stem}_compat.json" compat "$ds" - "$OUT/verify/$ds/$E3/${name}_compat_contract.json" \
      "${arm}_s${seed}=$out" >> "$stem.log" 2>&1 || { echo "[tfsr] contract check FAILED ($name compat)"; return 22; }
    "$PY" -I "$B/tf_sr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
      "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[tfsr] verify gate FAILED ($name)"; return 12; }
    echo "[tfsr] $ds $E3 $name gate pass $(date '+%H:%M:%S')"
  done < <("$PY" -I - "$MAN" "$ds" "$EP" <<'PYEOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["epoch"] != int(sys.argv[3]):
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "stored_code_gate" else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["seed"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
PYEOF
)
  score3 "$ds" "$E3" || return $?
  mkdir -p "$OUT/da" || return 2
  for s in 42 43 44; do for arm in BU0 BU0TFS BU0TFD; do
    epd=$("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([e["epoch_dir"] for e in m["entries"] if e["dataset"]==sys.argv[2] and e["arm"]==sys.argv[3] and e["seed"]==int(sys.argv[4]) and e["epoch"]==int(sys.argv[5])][0])' "$MAN" "$ds" "$arm" "$s" "$EP") || return 15
    timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" stageRA/collision_decomp.py \
      --result_dir "$epd" --out "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.json" > "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.log" 2>&1 \
      || { echo "[tfsr] collision $ds $E3 $arm s$s failed"; return 15; }
    timeout --kill-after=60 1800 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$TD/stageV7/u2_usage.py" \
      --run "$epd" --ckpt "model_state_dict.pth" --out "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.json" \
      > "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.log" 2>&1 || { echo "[tfsr] usage $ds $E3 $arm s$s failed"; return 15; }
  done; done
  echo "[tfsr] $ds $E3 D-a complete $(date '+%F %T')"
  return 0
}

pids=(); names=()
for ds in coco nus flickr; do
  for EP in $("$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds"); do
    stream $ds $EP > "$OUT/stream_${ds}_e$EP.log" 2>&1 & pids+=($!); names+=("${ds}_e$EP")
  done
done
src=0; i=0
for p in "${pids[@]}"; do wait $p; r=$?; echo "[tfsr] stream ${names[$i]} rc=$r"; [ $r -eq 0 ] || src=20; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[tfsr\]' | tail -60
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[tfsr] post-run pins rc=$PRC"
mkdir -p "$OUT/caps" || exit 2
"$PY" -I "$CAP" --cap 1073741824 --out "$OUT/caps/sr.json" --dir "$OUT/codes" --dir "$OUT/verify" --dir "$OUT/score" --dir "$OUT/pairs" \
  || { echo "[tfsr] SR output over 1 GiB or missing (kept)"; exit 17; }
"$PY" -I "$CAP" --cap 209715200 --out "$OUT/caps/da.json" --dir "$OUT/da" || { echo "[tfsr] D-a output over 200 MiB or missing (kept)"; exit 18; }
USED=$(du -sb "$OUT" | cut -f1); echo "[tfsr] output bytes $USED"
[ "$USED" -le 2147483648 ] || { echo "[tfsr] overall output over 2 GiB (kept)"; exit 19; }
[ $PRC -eq 0 ] || exit 12
[ $src -eq 0 ] || { echo "[tfsr] at least one stream failed (its rows are NOT ESTABLISHED)"; exit 20; }
echo "[tfsr] all done $(date '+%F %T %Z')"
exit 0
