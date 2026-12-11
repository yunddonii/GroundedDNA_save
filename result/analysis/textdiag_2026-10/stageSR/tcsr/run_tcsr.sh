#!/usr/bin/env bash
# TCSR runner (PREPARED; runs only after supervision clearance of this exact package). One invocation = the one attempt.
# No training. CPU only. Steps, stop at the first failure, no retry, no overwrite:
#   preflight  PINS_TCSR.txt all match; manifest sha = fixed value; output directory absent
#   7 extractions in manifest order (CTRL_s42 first = positive control, then BASE / TC by seed), each:
#     tcsr_check entry -> the attempt-2 extraction command (BIOG wrapper + sr_codes.py, CPU, timeout; plus HF_HUB_OFFLINE=1 /
#     TRANSFORMERS_OFFLINE=1 so no Hub metadata query is made -- covered by the CTRL gate, which runs the same command) ->
#     sr_score --compat (CTRL with --expect = the attempt-2 legacy value) -> tcsr_check verify (gate)
#   3 paired scorings  coco_TC_vs_BASE_s<seed> (sr_score unchanged, --baseline BASE_s<seed>), timeout 2400 s each
#   table (tcsr_table.py, reads the score / verify files only); post-run pins (rc 12 if changed); output cap 200 MiB.
# Exit: 0 ok; 2 preflight; 3 pins; 4 output exists; 5 entry identity; 10 extraction; 11 compat; 12 verify gate / post pins;
#       13 scoring; 14 table; 15 output cap.
# Usage: run_tcsr.sh
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr
S=$(dirname "$T")
TD=$(dirname "$S")
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$T/PINS_TCSR.txt
PINSJ=$T/PINS_TCSR.json
MAN=$T/tcsr_manifest.json
MAN_SHA=aa5256944d4b960ec3d7c0cb2f31e7a4891100179306aefa2afc939793021698
OUT=$T/out
cd "$TD" || exit 2
sha256sum -c --quiet "$PINS" || { echo "[tcsr] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[tcsr] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[tcsr] $OUT exists; TCSR runs once"; exit 4; }
mkdir -p "$OUT/codes" "$OUT/verify" "$OUT/score" || exit 2
echo "[tcsr] preflight ok; start $(date '+%F %T %Z')"
N=$("$PY" -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["entries"]))' "$MAN") || exit 2
exec 3< <("$PY" -I - "$MAN" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "attempt2_code_gate" else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
done_n=0
while IFS=$'\t' read -r -u 3 i name epd out tmo thr exp; do
  stem=${out%.npz}
  "$PY" -I "$T/tcsr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[tcsr] identity check failed before $name; nothing run"; exit 5; }
  echo "[tcsr] $((i+1))/$N $name extract $(date '+%H:%M:%S') timeout ${tmo}s threads $thr"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" \
    CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nice -n 10 \
    "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[tcsr] extraction failed rc=$rc ($name); log $stem.log; no retry"; exit 10; }
  if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
  env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset coco \
    --codes "${name}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[tcsr] compat failed rc=$rc ($name); no retry"; exit 11; }
  "$PY" -I "$T/tcsr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
    "$OUT/verify/${name}_verify.json" >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[tcsr] verify gate FAILED ($name); see $OUT/verify/${name}_verify.json; stop"; exit 12; }
  done_n=$((done_n+1))
  echo "[tcsr] $((i+1))/$N $name done $(date '+%H:%M:%S') gate pass"
done
exec 3<&-
[ "$done_n" -eq "$N" ] || { echo "[tcsr] only $done_n of $N entries ran"; exit 2; }
for s in 42 43 44; do
  t0=$(date +%s); echo "[tcsr] score coco_TC_vs_BASE_s$s start $(date '+%T') timeout 2400s"
  timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
    --dataset coco --codes "TC_s$s=$OUT/codes/TC_coco_s$s.npz" --codes "BASE_s$s=$OUT/codes/BASE_coco_s$s.npz" \
    --baseline "BASE_s$s" --out "$OUT/score/coco_TC_vs_BASE_s$s.json" > "$OUT/score/coco_TC_vs_BASE_s$s.log" 2>&1
  rc=$?
  echo "[tcsr] score s$s rc=$rc $(( $(date +%s) - t0 ))s"
  [ "$rc" -eq 0 ] || { echo "[tcsr] scoring stopped at s$s (rc $rc); later runs not started"; exit 13; }
done
"$PY" -I "$T/tcsr_table.py" --score_dir "$OUT/score" --verify_dir "$OUT/verify" --out "$OUT/TCSR_TABLE.md" > "$OUT/table.log" 2>&1 \
  || { echo "[tcsr] table failed (see $OUT/table.log)"; exit 14; }
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[tcsr] post-run pins rc=$PRC"
USED=$(du -sb "$OUT" | cut -f1); echo "[tcsr] output bytes $USED"
[ "$USED" -le 209715200 ] || { echo "[tcsr] output cap exceeded"; exit 15; }
[ $PRC -eq 0 ] || exit 12
echo "[tcsr] all done $(date '+%F %T %Z')"
exit 0
