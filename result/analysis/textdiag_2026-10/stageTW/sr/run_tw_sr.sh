#!/usr/bin/env bash
# TW SR scoring runner (PREREGISTRATION_TW.md section 3.3). One invocation = the one attempt. No training, CPU only. Derived from
# stageBI/run_bi.sh (diff kept in run_tw_sr_vs_bi.diff): the SAME extraction / compat / verify / paired-scoring / near / table / D-a
# command lines; the changes are (1) arms BU0 (stored_code_gate = the bridge to the stageBI stored BU0 codes) then BU0TW in each
# (dataset, endpoint) stream; a failed bridge stops that stream; (2) one family F3 = BU0TW vs BU0; (3) the manifest sha is not a literal:
# it is read from PINS_TWSR.json (manifest_sha256) after PINS_TWSR.txt, which pins that JSON, verifies (the manifest can only be built after
# the BU0TW cells exist); (4) preflight also needs stageTW/out/cells/CELLS_OK.json pass; (5) no verdict tool (descriptive readings).
#   preflight  PINS_TWSR.txt all match; manifest sha = PINS_TWSR.json record; out/ absent; CELLS_OK pass; STATIC identity of EVERY entry
#              (tw_sr_check static) -> any mismatch stops here with zero extractions (rc 5)
#   six streams in parallel (dataset x endpoint), each sequential: 6 entries (entry check -> extraction -> compat -> verify gate) -> F3:
#     3 paired scorings + 3 near records + table -> D-a for its 6 runs (collision_decomp.py and u2_usage.py)
#   after all streams end: post-run pins; output caps after completion (outputs kept on failure):
#     SR 2 GiB = out/codes + out/verify + out/score + out/near + TW_TABLE_* + table_*.log (rc 17); D-a 200 MiB = out/da (rc 18);
#     overall out/ 3 GiB (rc 19, in addition, never instead)
# Environment of every model call = the SR runners' (GDNA_NUM_SEMANTIC_PARTS=5, CPU, HF / transformers offline, -u PYTHONPATH -u POSTBIO_DUMP).
# Exit: 0 ok; 2 setup; 3 pins; 4 output exists; 5 identity; 8 cells evidence missing; 12 post pins; 17 SR cap; 18 D-a cap; 19 overall cap;
# 20 a stream failed (its own log names the step: 10 extraction, 11 compat, 12 verify gate, 13 scoring, 14 table, 15 D-a, 21 near)
set -u
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/sr
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
CAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/tcx_output_cap.py
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$B/PINS_TWSR.txt
PINSJ=$B/PINS_TWSR.json
MAN=$B/tw_sr_manifest.json
CELLS_OK=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/out/cells/CELLS_OK.json
OUT=$B/out
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
cd "$TD" || exit 2
sha256sum -c --quiet "$PINS" || { echo "[twsr] pins broken"; exit 3; }
MAN_SHA=$("$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1]))["manifest_sha256"]; assert len(v) == 64; print(v)' "$PINSJ") \
  || { echo "[twsr] no manifest sha in PINS_TWSR.json"; exit 2; }
"$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["pass"] is True and d["arm"] == "BU0TW" and d["tw"] == "cells"' "$CELLS_OK" \
  || { echo "[twsr] no passing BU0TW CELLS_OK.json"; exit 8; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[twsr] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[twsr] $OUT exists; runs once"; exit 4; }
"$PY" -I "$B/tw_sr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[twsr] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[twsr] preflight ok; start $(date '+%F %T %Z')"

family() {   # family <ds> <E3> <EP> <T2> <BASE> <FAM>: 3 paired scorings + near + table
  local ds=$1 E3=$2 EP=$3 T2=$4 BA=$5 FAM=$6 s rc sd nd
  sd="$OUT/score/$FAM/$ds/$E3"; nd="$OUT/near/$FAM/$ds/$E3"
  mkdir -p "$sd" "$nd" || return 2
  for s in 42 43 44; do
    [ -s "$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" ] && [ -s "$OUT/codes/$ds/$E3/${BA}_${ds}_s$s.npz" ] || { echo "[twsr] $ds $FAM $E3 s$s codes missing"; return 13; }
    timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
      --dataset "$ds" --codes "${T2}_s$s=$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" --codes "${BA}_s$s=$OUT/codes/$ds/$E3/${BA}_${ds}_s$s.npz" \
      --baseline "${BA}_s$s" --out "$sd/${ds}_${T2}_vs_${BA}_s$s.json" > "$sd/${ds}_${T2}_vs_${BA}_s$s.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[twsr] scoring stopped at $ds $FAM $E3 s$s (rc $rc)"; return 13; }
    timeout --kill-after=60 1200 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I "$T/t2_near.py" --dataset "$ds" \
      --t2 "${T2}_s$s=$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" --base "${BA}_s$s=$OUT/codes/$ds/$E3/${BA}_${ds}_s$s.npz" \
      --score "$sd/${ds}_${T2}_vs_${BA}_s$s.json" --out "$nd/${ds}_${T2}_vs_${BA}_s${s}_near.json" > "$nd/${ds}_${T2}_vs_${BA}_s${s}_near.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[twsr] near record failed at $ds $FAM $E3 s$s (rc $rc)"; return 21; }
  done
  "$PY" -I "$T/t2_table.py" --dataset "$ds" --epoch "$EP" --t2 "$T2" --base "$BA" --score_dir "$sd" --verify_dir "$OUT/verify/$ds/$E3" \
    --near_dir "$nd" --own_other --out "$OUT/TW_TABLE_${FAM}_${ds}_$E3.md" > "$OUT/table_${FAM}_${ds}_$E3.log" 2>&1 || { echo "[twsr] table $FAM $ds $E3 failed"; return 14; }
  echo "[twsr] $ds $FAM $E3 table done $(date '+%F %T')"
  return 0
}

stream() {   # stream <ds> <EP>: BU0 (bridge) first, then BU0TW; F3; then D-a for the 6 runs
  local ds=$1 EP=$2 E3 i name arm seed epd out tmo thr exp stem rc s
  E3=$(printf 'e%03d' $EP)
  mkdir -p "$OUT/codes/$ds/$E3" "$OUT/verify/$ds/$E3" || return 2
  while IFS=$'\t' read -r i name arm seed epd out tmo thr exp; do
    stem=${out%.npz}
    "$PY" -I "$B/tw_sr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[twsr] identity check failed before $name"; return 5; }
    echo "[twsr] $ds $E3 $name extract $(date '+%H:%M:%S')"
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \
      "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[twsr] extraction failed rc=$rc ($name); log $stem.log"; return 10; }
    if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
    env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \
      --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[twsr] compat failed rc=$rc ($name)"; return 11; }
    "$PY" -I "$B/tw_sr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
      "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
    rc=$?; [ "$rc" -eq 0 ] || { echo "[twsr] verify gate FAILED ($name)"; return 12; }
    echo "[twsr] $ds $E3 $name gate pass $(date '+%H:%M:%S')"
  done < <("$PY" -I - "$MAN" "$ds" "$EP" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["epoch"] != int(sys.argv[3]):
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "stored_code_gate" else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["seed"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
  family "$ds" "$E3" "$EP" BU0TW BU0 F3 || return $?
  mkdir -p "$OUT/da" || return 2
  for s in 42 43 44; do for arm in BU0 BU0TW; do
    epd=$("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([e["epoch_dir"] for e in m["entries"] if e["dataset"]==sys.argv[2] and e["arm"]==sys.argv[3] and e["seed"]==int(sys.argv[4]) and e["epoch"]==int(sys.argv[5])][0])' "$MAN" "$ds" "$arm" "$s" "$EP") || return 15
    timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" stageRA/collision_decomp.py \
      --result_dir "$epd" --out "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.json" > "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.log" 2>&1 \
      || { echo "[twsr] collision $ds $E3 $arm s$s failed"; return 15; }
    timeout --kill-after=60 1800 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$TD/stageV7/u2_usage.py" \
      --run "$epd" --ckpt "model_state_dict.pth" --out "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.json" \
      > "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.log" 2>&1 || { echo "[twsr] usage $ds $E3 $arm s$s failed"; return 15; }
  done; done
  echo "[twsr] $ds $E3 D-a complete $(date '+%F %T')"
  return 0
}

pids=(); names=()
for ds in coco nus flickr; do
  for EP in $("$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds"); do
    stream $ds $EP > "$OUT/stream_${ds}_e$EP.log" 2>&1 & pids+=($!); names+=("${ds}_e$EP")
  done
done
src=0; i=0
for p in "${pids[@]}"; do wait $p; r=$?; echo "[twsr] stream ${names[$i]} rc=$r"; [ $r -eq 0 ] || src=20; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[bi\]' | tail -40
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[twsr] post-run pins rc=$PRC"
mkdir -p "$OUT/caps" || exit 2
SRF=(); for f in "$OUT"/TW_TABLE_*.md "$OUT"/TW_TABLE_*.json "$OUT"/table_*.log; do [ -e "$f" ] && SRF+=(--file "$f"); done
"$PY" -I "$CAP" --cap 2147483648 --out "$OUT/caps/sr_extraction.json" --dir "$OUT/codes" --dir "$OUT/verify" --dir "$OUT/score" --dir "$OUT/near" "${SRF[@]}" \
  || { echo "[twsr] SR output over 2 GiB or missing (kept)"; exit 17; }
"$PY" -I "$CAP" --cap 209715200 --out "$OUT/caps/da.json" --dir "$OUT/da" || { echo "[twsr] D-a output over 200 MiB or missing (kept)"; exit 18; }
USED=$(du -sb "$OUT" | cut -f1); echo "[twsr] output bytes $USED"
[ "$USED" -le 3221225472 ] || { echo "[twsr] overall output over 3 GiB (kept)"; exit 19; }
[ $PRC -eq 0 ] || exit 12
[ $src -eq 0 ] || { echo "[twsr] at least one stream failed (its rows are NOT ESTABLISHED)"; exit 20; }
echo "[twsr] all done $(date '+%F %T %Z')"
exit 0
