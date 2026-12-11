#!/usr/bin/env bash
# T2CT scoring runner (PREPARED; runs only after supervision review of this exact package). One invocation = the one attempt. No training,
# CPU only. Adapted from stageTCX/score/run_tcxscore.sh (ea7244e9 package): the SAME extraction / compat / verify / paired-scoring / D-a
# command lines; the changes are (1) six streams, one per (dataset, family) -- CUR = CTRLCUR, CURB, CURT2; CPD = CTRLCPD, CPDB, CPDT2 --
# instead of three per dataset (the families never share a scoring, a table or a verdict); (2) the stored-code gate kinds
# attempt2_code_gate (CTRL) and stored_code_gate (CPDB = G-reuse bridge) both pass --expect to compat and are gated in verify;
# (3) after each paired scoring, t2_near.py (near pair counts, gated on the scorer's exact counts); (4) one table per (family, dataset,
# endpoint) with near rows, own - other advantage rows and only its own family's verify records (supervision 68); (5) one verdict per
# family (t2_verdict.py --require_near).
#   preflight  PINS_T2SCORE.txt all match; manifest sha = fixed value; out/ absent; STATIC identity of EVERY entry (t2sr_check static)
#              -> any mismatch stops here with zero extractions (rc 5)
#   six streams in parallel, each sequential: for each endpoint (P, e059, early): its CTRL first (at P), then its 6 entries (entry check
#     -> extraction -> compat -> verify gate) -> 3 paired scorings T2_s vs B_s -> 3 near records -> t2_table.py; then D-a at P and e059
#     for its 6 runs (collision_decomp.py and u2_usage.py; 24 jobs per stream)
#   after all streams end: t2_verdict.py for each family whose three streams ended 0 (a failed stream = no verdict for its family, exit
#     20 at the end); post-run pins; output caps after completion (outputs kept on failure):
#     SR extraction 2 GiB = out/codes + out/verify + out/score + out/near + T2_TABLE_* + table_*.log (rc 17); D-a 200 MiB = out/da (rc 18);
#     overall out/ 3 GiB (rc 19, in addition, never instead)
# Environment of every model call = the SR runners' (GDNA_NUM_SEMANTIC_PARTS=5, CPU, HF / transformers offline, -u PYTHONPATH -u POSTBIO_DUMP).
# Exit: 0 ok; 2 setup; 3 pins; 4 output exists; 5 identity; 10 extraction; 11 compat; 12 verify gate / post pins; 13 scoring;
#       14 table; 15 D-a; 16 verdict; 17 SR cap; 18 D-a cap; 19 overall cap; 20 a stream failed (its own log names the step); 21 near
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
CAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/tcx_output_cap.py
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$T/PINS_T2SCORE.txt
PINSJ=$T/PINS_T2SCORE.json
MAN=$T/t2sr_manifest.json
MAN_SHA=d6fd0d8872a6ff6bc190b46770f3763a889b59f9edaa098ad64c733d89dcced5
OUT=$T/out
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0
cd "$TD" || exit 2
[ "$MAN_SHA" != "@MAN_SHA""@" ] || { echo "[t2score] manifest sha placeholder not filled"; exit 2; }
sha256sum -c --quiet "$PINS" || { echo "[t2score] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[t2score] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[t2score] $OUT exists; runs once"; exit 4; }
"$PY" -I "$T/t2sr_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[t2score] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[t2score] preflight ok; start $(date '+%F %T %Z')"

stream() {   # stream <ds> <family> : SR entries of the family in manifest order, per-endpoint scorings + near + table, then D-a at P and e059
  local ds=$1 fam=$2 T2 B EP E3 i name arm seed epd out tmo thr exp stem rc s sd nd
  case $fam in CUR) T2=CURT2; B=CURB ;; CPD) T2=CPDT2; B=CPDB ;; *) return 2 ;; esac
  for EP in $("$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds"); do
    E3=$(printf 'e%03d' $EP)
    sd="$OUT/score/$fam/$ds/$E3"; nd="$OUT/near/$fam/$ds/$E3"
    mkdir -p "$OUT/codes/$ds/$E3" "$OUT/verify/$ds/$E3" "$sd" "$nd" || return 2
    while IFS=$'\t' read -r i name arm seed epd out tmo thr exp; do
      stem=${out%.npz}
      "$PY" -I "$T/t2sr_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[t2score] identity check failed before $name"; return 5; }
      echo "[t2score] $ds $fam $name extract $(date '+%H:%M:%S')"
      timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 \
        "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$epd" --out "$out" > "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[t2score] extraction failed rc=$rc ($name); log $stem.log"; return 10; }
      if [ "$exp" != "-" ]; then XP=(--expect "$exp"); else XP=(); fi
      env OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" timeout 1800 "$PY" "$S/sr_score.py" --dataset "$ds" \
        --codes "${arm}_s${seed}=$out" --compat "${XP[@]}" --out "${stem}_compat.json" >> "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[t2score] compat failed rc=$rc ($name)"; return 11; }
      "$PY" -I "$T/t2sr_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
        "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[t2score] verify gate FAILED ($name)"; return 12; }
      echo "[t2score] $ds $fam $name gate pass $(date '+%H:%M:%S')"
    done < <("$PY" -I - "$MAN" "$ds" "$EP" "$fam" <<'EOF'
import json, sys
fam_arms = {"CUR": ("CTRLCUR", "CURB", "CURT2"), "CPD": ("CTRLCPD", "CPDB", "CPDT2")}[sys.argv[4]]
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["epoch"] != int(sys.argv[3]) or e["arm"] not in fam_arms:
        continue
    ref = e["reference"]
    exp = repr(ref["legacy_mAP_at_R"]) if ref["kind"] in ("attempt2_code_gate", "stored_code_gate") else "-"
    print("\t".join(str(x) for x in (i, e["name"], e["arm"], e["seed"], e["epoch_dir"], e["out_npz"], e["timeout_s"], e["threads"], exp)))
EOF
)
    for s in 42 43 44; do
      [ -s "$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" ] && [ -s "$OUT/codes/$ds/$E3/${B}_${ds}_s$s.npz" ] || { echo "[t2score] $ds $fam $E3 s$s codes missing"; return 13; }
      timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
        --dataset "$ds" --codes "${T2}_s$s=$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" --codes "${B}_s$s=$OUT/codes/$ds/$E3/${B}_${ds}_s$s.npz" \
        --baseline "${B}_s$s" --out "$sd/${ds}_${T2}_vs_${B}_s$s.json" > "$sd/${ds}_${T2}_vs_${B}_s$s.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[t2score] scoring stopped at $ds $fam $E3 s$s (rc $rc)"; return 13; }
      timeout --kill-after=60 1200 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I "$T/t2_near.py" --dataset "$ds" \
        --t2 "${T2}_s$s=$OUT/codes/$ds/$E3/${T2}_${ds}_s$s.npz" --base "${B}_s$s=$OUT/codes/$ds/$E3/${B}_${ds}_s$s.npz" \
        --score "$sd/${ds}_${T2}_vs_${B}_s$s.json" --out "$nd/${ds}_${T2}_vs_${B}_s${s}_near.json" > "$nd/${ds}_${T2}_vs_${B}_s${s}_near.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[t2score] near record failed at $ds $fam $E3 s$s (rc $rc)"; return 21; }
    done
    "$PY" -I "$T/t2_table.py" --dataset "$ds" --epoch "$EP" --t2 "$T2" --base "$B" --score_dir "$sd" --verify_dir "$OUT/verify/$ds/$E3" \
      --ctrl "CTRL$fam" --near_dir "$nd" --own_other --out "$OUT/T2_TABLE_${fam}_${ds}_$E3.md" > "$OUT/table_${fam}_${ds}_$E3.log" 2>&1 || { echo "[t2score] table $fam $ds $E3 failed"; return 14; }
    echo "[t2score] $ds $fam pass $E3 complete $(date '+%F %T')"
  done
  mkdir -p "$OUT/da" || return 2
  local P; P=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["primary"][sys.argv[2]])' "$MAN" "$ds")
  for EP in $P 59; do
    E3=$(printf 'e%03d' $EP)
    for s in 42 43 44; do for arm in $B $T2; do
      epd=$("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print([e["epoch_dir"] for e in m["entries"] if e["dataset"]==sys.argv[2] and e["arm"]==sys.argv[3] and e["seed"]==int(sys.argv[4]) and e["epoch"]==int(sys.argv[5])][0])' "$MAN" "$ds" "$arm" "$s" "$EP") || return 15
      timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" stageRA/collision_decomp.py \
        --result_dir "$epd" --out "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.json" > "$OUT/da/collision_${ds}_${E3}_${arm}_s$s.log" 2>&1 \
        || { echo "[t2score] collision $ds $E3 $arm s$s failed"; return 15; }
      timeout --kill-after=60 1800 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$TD/stageV7/u2_usage.py" \
        --run "$epd" --ckpt "model_state_dict.pth" --out "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.json" \
        > "$OUT/da/usage_${ds}_${E3}_${arm}_s$s.log" 2>&1 || { echo "[t2score] usage $ds $E3 $arm s$s failed"; return 15; }
    done; done
  done
  echo "[t2score] $ds $fam D-a complete $(date '+%F %T')"
  return 0
}

pids=(); names=()
for ds in coco nus flickr; do for fam in CUR CPD; do stream $ds $fam > "$OUT/stream_${ds}_$fam.log" 2>&1 & pids+=($!); names+=("${ds}_$fam"); done; done
src=0; fail_CUR=0; fail_CPD=0; i=0
for p in "${pids[@]}"; do wait $p; r=$?; echo "[t2score] stream ${names[$i]} rc=$r"
  if [ $r -ne 0 ]; then src=20; case ${names[$i]} in *_CUR) fail_CUR=1 ;; *_CPD) fail_CPD=1 ;; esac; fi; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[t2score\]' | tail -30
# (PREREGISTRATION_T2CT §3 G-reuse: a failed bridge stops THAT comparison) a family's verdict needs only its own three streams; a failed
# stream never yields a verdict for its family, and the run still exits 20
vrc=0
if [ $fail_CUR -eq 0 ]; then
  "$PY" -I "$T/t2_verdict.py" --tables "$OUT" --da "$OUT/da" --t2 CURT2 --base CURB --prefix T2_TABLE_CUR --require_near \
    --out "$OUT/T2_VERDICT_CUR.json" > "$OUT/verdict_CUR.log" 2>&1 || { echo "[t2score] verdict CUR failed"; vrc=16; }
else echo "[t2score] a CUR stream failed: no CUR verdict (NOT ESTABLISHED)"; fi
if [ $fail_CPD -eq 0 ]; then
  "$PY" -I "$T/t2_verdict.py" --tables "$OUT" --da "$OUT/da" --t2 CPDT2 --base CPDB --prefix T2_TABLE_CPD --require_near \
    --out "$OUT/T2_VERDICT_CPD.json" > "$OUT/verdict_CPD.log" 2>&1 || { echo "[t2score] verdict CPD failed"; vrc=16; }
else echo "[t2score] a CPD stream failed: no CPD verdict (NOT ESTABLISHED)"; fi
sha256sum -c --quiet "$PINS"; PRC=$?
echo "[t2score] post-run pins rc=$PRC"
mkdir -p "$OUT/caps" || exit 2
SRF=(); for f in "$OUT"/T2_TABLE_*.md "$OUT"/T2_TABLE_*.json "$OUT"/table_*.log; do SRF+=(--file "$f"); done
"$PY" -I "$CAP" --cap 2147483648 --out "$OUT/caps/sr_extraction.json" --dir "$OUT/codes" --dir "$OUT/verify" --dir "$OUT/score" --dir "$OUT/near" "${SRF[@]}" \
  || { echo "[t2score] SR extraction output over 2 GiB or missing (kept)"; exit 17; }
"$PY" -I "$CAP" --cap 209715200 --out "$OUT/caps/da.json" --dir "$OUT/da" || { echo "[t2score] D-a output over 200 MiB or missing (kept)"; exit 18; }
USED=$(du -sb "$OUT" | cut -f1); echo "[t2score] output bytes $USED"
[ "$USED" -le 3221225472 ] || { echo "[t2score] overall output over 3 GiB (kept)"; exit 19; }
[ $PRC -eq 0 ] || exit 12
[ $src -eq 0 ] || { echo "[t2score] at least one stream failed (its family has no verdict)"; exit 20; }
[ $vrc -eq 0 ] || exit 16
echo "[t2score] all done $(date '+%F %T %Z')"
exit 0
