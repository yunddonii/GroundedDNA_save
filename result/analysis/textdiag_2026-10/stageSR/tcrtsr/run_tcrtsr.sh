#!/usr/bin/env bash
# TCRTSR runner (PREPARED; runs only after supervision review of this exact package). One invocation = the one attempt. No training,
# CPU only. Adapted from stageSR/tcsr/run_tcsr.sh (b8148ee9); the diff is kept as run_tcrtsr_vs_run_tcsr.diff. Stops at the first
# failure; no retry, no overwrite.
#   preflight  PINS_TCRTSR.txt all match; manifest sha = fixed value; out/ absent;
#              STATIC identity of EVERY entry (tcrtsr_check static: file = runtime sidecar = manifest = PIN, epochs, args, config,
#              CTRL reference, output absence) -> any mismatch, in any entry, stops here with zero extractions (rc 5)
#   pass e044 (PRIMARY): CTRL_s42_e044 first (positive control: arrays = attempt-2 code bitwise), then BASE / TC x s42-44; each:
#              tcrtsr_check entry -> the attempt-2 extraction command (BIOG wrapper + sr_codes.py, CPU, HF offline) ->
#              sr_score --compat (CTRL with --expect) -> tcrtsr_check verify (gate)
#              -> 3 paired scorings (TC_s vs BASE_s) -> table TCRTSR_TABLE_e044.md
#   pass e019, pass e004 (fixed sensitivity epochs): the same for their 6 entries, then their scorings and table
#   post-run pins (rc 12 if changed); output cap 600 MiB (checked after completion, not a real-time quota)
# Exit: 0 ok; 2 preflight; 3 pins; 4 output exists; 5 identity (static or entry); 10 extraction; 11 compat; 12 verify gate / post pins;
#       13 scoring; 14 table; 15 output cap.
# Usage: run_tcrtsr.sh
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$T/PINS_TCRTSR.txt
PINSJ=$T/PINS_TCRTSR.json
MAN=$T/tcrtsr_manifest.json
MAN_SHA=43b08bb54f86220767f61f3a9c395b30a9dd11be96d053f7412455f1e5f989ea
OUT=$T/out
cd "$TD" || exit 2
sha256sum -c --quiet "$PINS" || { echo "[tcrtsr] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[tcrtsr] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[tcrtsr] $OUT exists; TCRTSR runs once"; exit 4; }
"$PY" -I "$T/tcrtsr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[tcrtsr] static identity refused; zero extractions"; exit 5; }
echo "[tcrtsr] preflight ok; start $(date '+%F %T %Z')"
N=$("$PY" -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["entries"]))' "$MAN") || exit 2
done_n=0
for EP in 44 19 4; do
  E3=$(printf 'e%03d' $EP)
  mkdir -p "$OUT/codes/$E3" "$OUT/verify/$E3" "$OUT/score/$E3" || exit 2
  exec 3< <("$PY" -I - "$MAN" "$EP" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["epoch"] != int(sys.argv[2]):
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "attempt2_code_gate" else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["seed"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
  while IFS=$'\t' read -r -u 3 i name arm seed epd out tmo thr exp; do
    stem=${out%.npz}
    "$PY" -I "$T/tcrtsr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[tcrtsr] identity check failed before $name; nothing run"; exit 5; }
    echo "[tcrtsr] $((i+1))/$N $name extract $(date '+%H:%M:%S') timeout ${tmo}s threads $thr"
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" \
      CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nice -n 10 \
      "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || { echo "[tcrtsr] extraction failed rc=$rc ($name); log $stem.log; no retry"; exit 10; }
    if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
    env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset coco \
      --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || { echo "[tcrtsr] compat failed rc=$rc ($name); no retry"; exit 11; }
    "$PY" -I "$T/tcrtsr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
      "$OUT/verify/$E3/${name}_verify.json" >> "$stem.log" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] || { echo "[tcrtsr] verify gate FAILED ($name); see $OUT/verify/$E3/${name}_verify.json; stop"; exit 12; }
    done_n=$((done_n+1))
    echo "[tcrtsr] $((i+1))/$N $name done $(date '+%H:%M:%S') gate pass"
  done
  exec 3<&-
  for s in 42 43 44; do
    [ -s "$OUT/codes/$E3/TC_coco_s$s.npz" ] && [ -s "$OUT/codes/$E3/BASE_coco_s$s.npz" ] || { echo "[tcrtsr] $E3 s$s codes missing"; exit 13; }
    t0=$(date +%s); echo "[tcrtsr] score $E3 coco_TC_vs_BASE_s$s start $(date '+%T') timeout 2400s"
    timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
      --dataset coco --codes "TC_s$s=$OUT/codes/$E3/TC_coco_s$s.npz" --codes "BASE_s$s=$OUT/codes/$E3/BASE_coco_s$s.npz" \
      --baseline "BASE_s$s" --out "$OUT/score/$E3/coco_TC_vs_BASE_s$s.json" > "$OUT/score/$E3/coco_TC_vs_BASE_s$s.log" 2>&1
    rc=$?
    echo "[tcrtsr] score $E3 s$s rc=$rc $(( $(date +%s) - t0 ))s"
    [ "$rc" -eq 0 ] || { echo "[tcrtsr] scoring stopped at $E3 s$s (rc $rc); later runs not started"; exit 13; }
  done
  "$PY" -I "$T/tcrtsr_table.py" --epoch "$EP" --score_dir "$OUT/score/$E3" --verify_dir "$OUT/verify/$E3" \
    --out "$OUT/TCRTSR_TABLE_$E3.md" > "$OUT/table_$E3.log" 2>&1 || { echo "[tcrtsr] table $E3 failed (see $OUT/table_$E3.log)"; exit 14; }
  echo "[tcrtsr] pass $E3 complete $(date '+%F %T %Z')"
done
[ "$done_n" -eq "$N" ] || { echo "[tcrtsr] only $done_n of $N entries ran"; exit 2; }
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[tcrtsr] post-run pins rc=$PRC"
USED=$(du -sb "$OUT" | cut -f1); echo "[tcrtsr] output bytes $USED"
[ "$USED" -le 629145600 ] || { echo "[tcrtsr] output cap exceeded"; exit 15; }
[ $PRC -eq 0 ] || exit 12
echo "[tcrtsr] all done $(date '+%F %T %Z')"
exit 0
