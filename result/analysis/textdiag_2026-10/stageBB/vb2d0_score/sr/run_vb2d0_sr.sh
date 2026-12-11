#!/usr/bin/env bash
# VB2D0 SR runner (PREPARED 2026-11-27; runs only after supervision review of this exact package). One invocation = the one attempt.
# No training, CPU only. Adapted from stageSR/tcrtsr/run_tcrtsr.sh (e4c16f8a); diff kept as run_vb2d0_sr_vs_run_tcrtsr.diff.
#   preflight  PINS_VB2D0_SR.txt all match; manifest sha = fixed value; out/ absent;
#              STATIC identity of EVERY entry (vb2d0_sr_check static: file = runtime sidecar = manifest = PIN, epochs, args, config,
#              CTRL / mideval references, output absence) -> any mismatch stops here with zero extractions (rc 5)
#   entries    CTRL_coco_s42_e044 first (positive control: arrays = the attempt-2 code bitwise), then FZ / VB2 / VB2D0 per dataset
#              (coco, nus, flickr) at the fixed endpoint; each: entry identity -> extraction (BIOG wrapper + sr_codes.py, CPU, HF offline)
#              -> sr_score --compat --expect <reference value> -> vb2d0_sr_check verify (GATE; for the suffix entries also legacy ==
#              the D-a mideval value of the same checkpoint)
#   scoring    per dataset: VB2D0 vs VB2 (primary) and VB2D0 vs FZ (secondary), paired bootstrap -> table VB2D0_SR_TABLE.md
#   post-run pins (rc 12 if changed); output cap 600 MiB (checked after completion)
# Exit: 0 ok; 2 preflight; 3 pins; 4 output exists; 5 identity; 10 extraction; 11 compat; 12 verify gate / post pins; 13 scoring;
#       14 table; 15 output cap.   Usage: run_vb2d0_sr.sh
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/sr
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$T/PINS_VB2D0_SR.txt
PINSJ=$T/PINS_VB2D0_SR.json
MAN=$T/vb2d0_sr_manifest.json
MAN_SHA=4aa515cca5c8f65a124b02b8458577903c11b88f895b0a606220a7069b571be7
OUT=$T/out
cd "$TD" || exit 2
sha256sum -c --quiet "$PINS" || { echo "[vb2d0-sr] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[vb2d0-sr] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[vb2d0-sr] $OUT exists; it runs once"; exit 4; }
"$PY" -I "$T/vb2d0_sr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[vb2d0-sr] static identity refused; zero extractions"; exit 5; }
echo "[vb2d0-sr] preflight ok; start $(date '+%F %T %Z')"
N=$("$PY" -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["entries"]))' "$MAN") || exit 2
mkdir -p "$OUT/codes/coco" "$OUT/codes/nus" "$OUT/codes/flickr" "$OUT/verify" "$OUT/score" || exit 2
done_n=0
exec 3< <("$PY" -I - "$MAN" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "attempt2_code_gate" else repr(ref["eval_mAP_at_R"])
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["dataset"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
while IFS=$'\t' read -r -u 3 i name arm ds epd out tmo thr exp; do
  stem=${out%.npz}
  "$PY" -I "$T/vb2d0_sr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[vb2d0-sr] identity check failed before $name; nothing run"; exit 5; }
  echo "[vb2d0-sr] $((i+1))/$N $name extract $(date '+%H:%M:%S') timeout ${tmo}s threads $thr"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" \
    CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nice -n 10 \
    "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[vb2d0-sr] extraction failed rc=$rc ($name); log $stem.log; no retry"; exit 10; }
  env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \
    --codes "${arm}_s42=$out" --compat --expect "$exp" --out "${stem}_compat.json" >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[vb2d0-sr] compat failed rc=$rc ($name); no retry"; exit 11; }
  "$PY" -I "$T/vb2d0_sr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
    "$OUT/verify/${name}_verify.json" >> "$stem.log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] || { echo "[vb2d0-sr] verify gate FAILED ($name); see $OUT/verify/${name}_verify.json; stop"; exit 12; }
  done_n=$((done_n+1))
  echo "[vb2d0-sr] $((i+1))/$N $name done $(date '+%H:%M:%S') gate pass"
done
exec 3<&-
[ "$done_n" -eq "$N" ] || { echo "[vb2d0-sr] only $done_n of $N entries ran"; exit 2; }
for ds in coco nus flickr; do
  for comp in VB2 FZ; do
    a=$OUT/codes/$ds/VB2D0_${ds}_s42.npz; b=$OUT/codes/$ds/${comp}_${ds}_s42.npz
    [ -s "$a" ] && [ -s "$b" ] || { echo "[vb2d0-sr] $ds codes missing"; exit 13; }
    t0=$(date +%s); echo "[vb2d0-sr] score ${ds}_VB2D0_vs_${comp} start $(date '+%T') timeout 2400s"
    timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
      --dataset "$ds" --codes "VB2D0_s42=$a" --codes "${comp}_s42=$b" --baseline "${comp}_s42" \
      --out "$OUT/score/${ds}_VB2D0_vs_${comp}_s42.json" > "$OUT/score/${ds}_VB2D0_vs_${comp}_s42.log" 2>&1
    rc=$?
    echo "[vb2d0-sr] score ${ds} ${comp} rc=$rc $(( $(date +%s) - t0 ))s"
    [ "$rc" -eq 0 ] || { echo "[vb2d0-sr] scoring stopped at ${ds} ${comp} (rc $rc); later scorings not started"; exit 13; }
  done
done
"$PY" -I "$T/vb2d0_sr_table.py" --score_dir "$OUT/score" --verify_dir "$OUT/verify" --out "$OUT/VB2D0_SR_TABLE.md" > "$OUT/table.log" 2>&1 \
  || { echo "[vb2d0-sr] table failed (see $OUT/table.log)"; exit 14; }
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[vb2d0-sr] post-run pins rc=$PRC"
USED=$(du -sb "$OUT" | cut -f1); echo "[vb2d0-sr] output bytes $USED"
[ "$USED" -le 629145600 ] || { echo "[vb2d0-sr] output cap exceeded"; exit 15; }
[ $PRC -eq 0 ] || exit 12
echo "[vb2d0-sr] all done $(date '+%F %T %Z')"
exit 0
