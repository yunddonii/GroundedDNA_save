#!/usr/bin/env bash
# TCX scoring runner (PREPARED; runs only after supervision review of this exact package). One invocation = the one attempt. No training,
# CPU only. SR part adapted from stageSR/tcrtsr/run_tcrtsr.sh (same extraction command, compat and verify gate per entry); dataset-aware.
#   preflight  PINS_TCXSCORE.txt all match; manifest sha = fixed value; out/ absent; STATIC identity of EVERY entry (tcxsr_check static)
#              -> any mismatch stops here with zero extractions (rc 5)
#   three dataset streams in parallel (coco, nus, flickr), each sequential:
#     CTRL_<ds> first (arrays = attempt-2 code bitwise, legacy = attempt-2 value), then for each endpoint in the manifest order
#     (P, e059, early): its 6 entries (entry check -> extraction -> compat -> verify gate) -> 3 paired scorings (TC_s vs BASE_s)
#     -> tcx_table.py; then D-a at P and e059 for the 6 runs: collision_decomp.py and u2_usage.py on each endpoint dir
#     (12 endpoint checkpoints, 24 jobs per dataset; 36 / 72 in total)
#   after all streams end 0: tcx_verdict.py; post-run pins; output caps after completion (outputs kept on failure):
#     SR extraction 2 GiB = out/codes + out/verify + out/score + TCX_TABLE_* + table_*.log (rc 17); D-a 200 MiB = out/da (rc 18);
#     overall out/ 3 GiB (rc 19, in addition, never instead)
# Environment of every model call = the SR runners' (GDNA_NUM_SEMANTIC_PARTS=5, CPU, HF / transformers offline, -u PYTHONPATH -u POSTBIO_DUMP).
# Exit: 0 ok; 2 setup; 3 pins; 4 output exists; 5 identity; 10 extraction; 11 compat; 12 verify gate / post pins; 13 scoring;
#       14 table; 15 D-a; 16 verdict; 17 SR cap; 18 D-a cap; 19 overall cap; 20 a dataset stream failed (its own log names the step)
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$T/PINS_TCXSCORE.txt
PINSJ=$T/PINS_TCXSCORE.json
MAN=$T/tcxsr_manifest.json
MAN_SHA=ea7244e96eb6162ca230f9ed959aee390dcff5d9acc040e15dc0bf516d0a3953
OUT=$T/out
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
cd "$TD" || exit 2
[ "$MAN_SHA" != "@MAN_SHA""@" ] || { echo "[tcxscore] manifest sha placeholder not filled"; exit 2; }
sha256sum -c --quiet "$PINS" || { echo "[tcxscore] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[tcxscore] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[tcxscore] $OUT exists; runs once"; exit 4; }
"$PY" -I "$T/tcxsr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[tcxscore] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[tcxscore] preflight ok; start $(date '+%F %T %Z')"

stream() {   # stream <ds> : SR entries in manifest order, per-endpoint scorings + table, then D-a at P and e059
  local ds=$1 EP E3 i name arm seed epd out tmo thr exp stem rc s
  for EP in $("$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds"); do
    E3=$(printf 'e%03d' $EP)
    mkdir -p "$OUT/codes/$ds/$E3" "$OUT/verify/$ds/$E3" "$OUT/score/$ds/$E3" || return 2
    while IFS=$'\t' read -r i name arm seed epd out tmo thr exp; do
      stem=${out%.npz}
      "$PY" -I "$T/tcxsr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[tcxscore] identity check failed before $name"; return 5; }
      echo "[tcxscore] $ds $name extract $(date '+%H:%M:%S')"
      timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \
        "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[tcxscore] extraction failed rc=$rc ($name); log $stem.log"; return 10; }
      if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
      env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \
        --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[tcxscore] compat failed rc=$rc ($name)"; return 11; }
      "$PY" -I "$T/tcxsr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
        "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[tcxscore] verify gate FAILED ($name)"; return 12; }
      echo "[tcxscore] $ds $name gate pass $(date '+%H:%M:%S')"
    done < <("$PY" -I - "$MAN" "$ds" "$EP" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["epoch"] != int(sys.argv[3]):
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] == "attempt2_code_gate" else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["seed"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
    for s in 42 43 44; do
      [ -s "$OUT/codes/$ds/$E3/TC_${ds}_s$s.npz" ] && [ -s "$OUT/codes/$ds/$E3/BASE_${ds}_s$s.npz" ] || { echo "[tcxscore] $ds $E3 s$s codes missing"; return 13; }
      timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
        --dataset "$ds" --codes "TC_s$s=$OUT/codes/$ds/$E3/TC_${ds}_s$s.npz" --codes "BASE_s$s=$OUT/codes/$ds/$E3/BASE_${ds}_s$s.npz" \
        --baseline "BASE_s$s" --out "$OUT/score/$ds/$E3/${ds}_TC_vs_BASE_s$s.json" > "$OUT/score/$ds/$E3/${ds}_TC_vs_BASE_s$s.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[tcxscore] scoring stopped at $ds $E3 s$s (rc $rc)"; return 13; }
    done
    "$PY" -I "$T/tcx_table.py" --dataset "$ds" --epoch "$EP" --score_dir "$OUT/score/$ds/$E3" --verify_dir "$OUT/verify/$ds/$E3" \
      --out "$OUT/TCX_TABLE_${ds}_$E3.md" > "$OUT/table_${ds}_$E3.log" 2>&1 || { echo "[tcxscore] table $ds $E3 failed"; return 14; }
    echo "[tcxscore] $ds pass $E3 complete $(date '+%F %T')"
  done
  mkdir -p "$OUT/da" || return 2
  local P; P=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["primary"][sys.argv[2]])' "$MAN" "$ds")
  for EP in $P 59; do
    E3=$(printf 'e%03d' $EP)
    for s in 42 43 44; do for arm in BASE TC; do
      epd=$("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([e["epoch_dir"] for e in m["entries"] if e["dataset"]==sys.argv[2] and e["arm"]==sys.argv[3] and e["seed"]==int(sys.argv[4]) and e["epoch"]==int(sys.argv[5])][0])' "$MAN" "$ds" "$arm" "$s" "$EP") || return 15
      timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" stageRA/collision_decomp.py \
        --result_dir "$epd" --out "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.json" > "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.log" 2>&1 \
        || { echo "[tcxscore] collision $ds $E3 $arm s$s failed"; return 15; }
      # (S1) --run = the pinned endpoint dir: u2_usage reads <run>/args.txt (the manifest's endpoint args.txt) and <run>/<ckpt>
      timeout --kill-after=60 1800 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$TD/stageV7/u2_usage.py" \
        --run "$epd" --ckpt "model_state_dict.pth" --out "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.json" \
        > "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.log" 2>&1 || { echo "[tcxscore] usage $ds $E3 $arm s$s failed"; return 15; }
    done; done
  done
  echo "[tcxscore] $ds D-a complete $(date '+%F %T')"
  return 0
}

pids=(); for ds in coco nus flickr; do stream $ds > "$OUT/stream_$ds.log" 2>&1 & pids+=($!); done
src=0; i=0; for p in "${pids[@]}"; do wait $p; r=$?; echo "[tcxscore] stream ${i} rc=$r"; [ $r -eq 0 ] || src=20; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[tcxscore\]' | tail -20
[ $src -eq 0 ] || { echo "[tcxscore] a dataset stream failed; no verdict"; exit 20; }
"$PY" -I "$T/tcx_verdict.py" --tables "$OUT" --da "$OUT/da" --out "$OUT/TCX_VERDICT.json" > "$OUT/verdict.log" 2>&1 || { echo "[tcxscore] verdict failed"; exit 16; }
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[tcxscore] post-run pins rc=$PRC"
# (S2) the two pre-registered caps, each on its own file set (checked after completion; outputs kept on failure), + the overall 3 GiB
mkdir -p "$OUT/caps" || exit 2
SRF=(); for f in "$OUT"/TCX_TABLE_*.md "$OUT"/TCX_TABLE_*.json "$OUT"/table_*.log; do SRF+=(--file "$f"); done
"$PY" -I "$T/tcx_output_cap.py" --cap 2147483648 --out "$OUT/caps/sr_extraction.json" --dir "$OUT/codes" --dir "$OUT/verify" --dir "$OUT/score" "${SRF[@]}" \
  || { echo "[tcxscore] SR extraction output over 2 GiB or missing (kept)"; exit 17; }
"$PY" -I "$T/tcx_output_cap.py" --cap 209715200 --out "$OUT/caps/da.json" --dir "$OUT/da" || { echo "[tcxscore] D-a output over 200 MiB or missing (kept)"; exit 18; }
USED=$(du -sb "$OUT" | cut -f1); echo "[tcxscore] output bytes $USED"
[ "$USED" -le 3221225472 ] || { echo "[tcxscore] overall output over 3 GiB (kept)"; exit 19; }
[ $PRC -eq 0 ] || exit 12
echo "[tcxscore] all done $(date '+%F %T %Z')"
exit 0
