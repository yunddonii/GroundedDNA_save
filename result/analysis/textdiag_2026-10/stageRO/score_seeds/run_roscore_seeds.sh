#!/usr/bin/env bash
# CPD + RO seed-expansion validation scoring runner (PREPARED; runs only after the 6 seed cells ended and the manifest / PIN are built and
# reviewed). One invocation = the one attempt; no automatic retry. No training, CPU only. Copy of stageRO/score/run_roscore.sh (956b7f5e;
# diff run_roscore_seeds_vs_run_roscore.diff): the SAME extraction / compat / verify / scoring / near / primary / mechanism / table command
# lines and the same exact-list checks; the changes are the roster and the names only:
#   - six streams, one per (dataset, seed in 43 / 44), base CPDXB only, arm RO only (CPDXB, CPDXBRO); seed 42 is NOT re-scored
#   - stream lists: 2 BASE rows (P, L) and 2 ARMS rows (RO at P, L) of that seed, checked exactly before any loop
#   - every record name carries the seed; tables RO_TABLE_CPDXB_s<seed>_<ds>_e<ep>; one verdict per seed (ro_seed_verdict.py, R2 binding)
#     when that seed's three streams ended 0; then ro_seed_summary.py (s42 verdict of stageRO/score + s43 + s44) when both seed verdicts
#     exist. A failed stream (incl. a failed base reproduction control or mechanism stream) = no verdict for that seed (NOT ESTABLISHED),
#     hence no 3-seed summary; partial artifacts kept; exit 20.
# Exit / stream codes as run_roscore.sh; 16 = a seed verdict or the summary failed.
# (f6 correction 2, 2026-12-03) Preflight also re-runs the ONE shared completion check (seeds/seed_completion.py verify) against the
# completion record and the PIN's "completion" section: the record COMPLETE, the PIN names it (path, sha) with the same evidence, every
# bound file (stored launch plan, exec / cmd manifests, each planned lane's status and tmux cmd / status) unchanged, and the check
# recomputed now COMPLETE. Refused -> exit 6 with zero extractions and no out/ (training NOT ESTABLISHED: technical, not scientific).
set -u
R=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score_seeds
V42=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score/out/RO_VERDICT_CPDXB.json
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
CAP=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/tcx_output_cap.py
EMB=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCS/out/caption_emb_mpnet.npz
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$R/PINS_ROSCORE_SEEDS.txt
PINSJ=$R/PINS_ROSCORE_SEEDS.json
MAN=$R/ro_seed_manifest.json
MAN_SHA=@MAN_SHA@
OUT=$R/out
SEEDS=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds
SC=$SEEDS/seed_completion.py
COMP=$SEEDS/completion/SEED_COMPLETION.json
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$TD" || exit 2
[ "$MAN_SHA" != "@MAN_SHA""@" ] || { echo "[roscore] manifest sha placeholder not filled"; exit 2; }
timeout 1800 sha256sum -c --quiet "$PINS" || { echo "[roscore] pins broken"; exit 3; }
[ "$(sha256sum "$MAN" | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[roscore] manifest sha differs from the fixed value"; exit 2; }
[ ! -e "$OUT" ] || { echo "[roscore] $OUT exists; runs once"; exit 4; }
timeout 600 "$PY" -I "$SC" verify --seeds-dir "$SEEDS" --record "$COMP" --pins-json "$PINSJ" || { echo "[roscore] training completion NOT ESTABLISHED or its evidence changed (seed_completion verify refused); zero extractions"; exit 6; }
timeout 1800 "$PY" -I "$R/ro_seed_check.py" static "$MAN" "$MAN_SHA" "$PINS" || { echo "[roscore] static identity refused; zero extractions"; exit 5; }
mkdir -p "$OUT" || exit 2
echo "[roscore] preflight ok; start $(date '+%F %T %Z')"

entries() {   # entries <ds> <base> <BASE|ARMS> <seed> : tab-separated manifest rows of this stream, manifest order
  timeout 120 "$PY" -I - "$MAN" "$1" "$2" "$3" "$4" <<'EOF'
import json, sys
for i, e in enumerate(json.load(open(sys.argv[1]))["entries"]):
    if e["dataset"] != sys.argv[2] or e["base"] != sys.argv[3] or (e["arm_type"] == "BASE") != (sys.argv[4] == "BASE") \
            or e["seed"] != int(sys.argv[5]):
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

check_lists() {   # check_lists <ds> <base> <seed> <BASE rows> <ARMS rows> <endpoints> : exactly the stream's fixed lists, else nonzero
  # (audit_RO_TSOT_score_package_20261203: every list is materialised with its exit status checked, then checked here BEFORE any loop)
  local ds=$1 base=$2 seed=$3 brows=$4 arows=$5 eps=$6 P EP at wantb wanta gotb gota
  case $ds in coco) P=44 ;; nus|flickr) P=9 ;; *) echo "[roscore] list check: unknown dataset $ds"; return 2 ;; esac
  [ "$eps" = "$P 59" ] || { echo "[roscore] list check: $ds endpoints '$eps' != '$P 59'"; return 2; }
  wantb=""; wanta=""
  for EP in $P 59; do
    wantb+="14 $(printf '%s_%s_s%s_e%03d' "$base" "$ds" "$seed" "$EP") $EP $base BASE"$'\n'
    for at in RO; do wanta+="14 $(printf '%s%s_%s_s%s_e%03d' "$base" "$at" "$ds" "$seed" "$EP") $EP $base$at $at"$'\n'; done
  done
  gotb=$(printf '%s\n' "$brows" | awk -F'\t' '{print NF, $2, $6, $3, $4}')$'\n'
  gota=$(printf '%s\n' "$arows" | awk -F'\t' '{print NF, $2, $6, $3, $4}')$'\n'
  [ "$gotb" = "$wantb" ] || { echo "[roscore] list check: $ds $base BASE rows (s$seed) are not exactly the 2 expected (P, L); nothing extracted"; return 2; }
  [ "$gota" = "$wanta" ] || { echo "[roscore] list check: $ds $base s$seed ARMS rows are not exactly the 2 expected (RO at P, L); nothing extracted"; return 2; }
  return 0
}

extract_one() {   # extract_one <i> <name> <arm> <arm_type> <seed> <epoch> <epoch_dir> <out> <timeout> <threads> <expect>
  local i=$1 name=$2 arm=$3 at=$4 seed=$5 ep=$6 epd=$7 out=$8 tmo=$9 thr=${10} exp=${11} stem rc E3 XP
  stem=${out%.npz}; E3=$(printf 'e%03d' "$ep")
  mkdir -p "$(dirname "$out")" "$OUT/verify/$ds/$E3" || return 2
  timeout 600 "$PY" -I "$R/ro_seed_check.py" entry "$MAN" "$MAN_SHA" "$i" || { echo "[roscore] identity check failed before $name"; return 5; }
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
  timeout 600 "$PY" -I "$R/ro_seed_check.py" verify "$MAN" "$MAN_SHA" "$i" "$stem.json" "${stem}_compat.json" "$PINSJ" \
    "$OUT/verify/$ds/$E3/${name}_verify.json" >> "$stem.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$at" = "BASE" ]; then echo "[roscore] BASE REPRODUCTION CONTROL FAILED at verify ($name): $base NOT ESTABLISHED"; return 30; fi
    echo "[roscore] verify gate FAILED ($name)"; return 12
  fi
  echo "[roscore] $ds $base $name gate pass $(date '+%H:%M:%S')"
  return 0
}

stream() {   # stream <ds> <seed>   (base CPDXB, arm RO)
  local ds=$1 seed=$2 base=CPDXB EP E3 i name arm at rseed ep epd out tmo thr exp rd ts mo rc sd nd pd stem brows arows eps rows
  # 0. materialise the stream's lists, each with its exit status checked, and check them exactly (2 BASE rows P, L; 2 ARMS rows RO P, L;
  #    endpoints P L) before ANY loop; every loop below reuses these checked lists
  brows=$(entries "$ds" "$base" BASE "$seed") || { echo "[roscore] $ds $base BASE list command failed (rc $?); nothing extracted"; return 2; }
  arows=$(entries "$ds" "$base" ARMS "$seed") || { echo "[roscore] $ds $base ARMS list command failed (rc $?); nothing extracted"; return 2; }
  eps=$(timeout 120 "$PY" -I -c 'import json,sys; print(" ".join(str(x) for x in json.load(open(sys.argv[1]))["epochs"][sys.argv[2]]))' "$MAN" "$ds") || { echo "[roscore] $ds endpoint list command failed (rc $?); nothing extracted"; return 2; }
  check_lists "$ds" "$base" "$seed" "$brows" "$arows" "$eps" || return 2
  # 1. both base reproduction controls (P, L) must pass before the first arm extraction; 2. arm extractions (manifest order)
  while IFS=$'\t' read -r -u 3 i name arm at rseed ep epd out tmo thr exp rd ts mo; do
    extract_one "$i" "$name" "$arm" "$at" "$rseed" "$ep" "$epd" "$out" "$tmo" "$thr" "$exp"; rc=$?
    [ "$rc" -eq 0 ] || return "$rc"
  done 3<<< "$brows"
  while IFS=$'\t' read -r -u 3 i name arm at rseed ep epd out tmo thr exp rd ts mo; do
    extract_one "$i" "$name" "$arm" "$at" "$rseed" "$ep" "$epd" "$out" "$tmo" "$thr" "$exp"; rc=$?
    [ "$rc" -eq 0 ] || return "$rc"
  done 3<<< "$arows"
  # 3. per endpoint and arm: paired SR scoring vs the own base -> near -> primary + code-based guards
  for EP in $eps; do
    E3=$(printf 'e%03d' "$EP")
    sd="$OUT/score/$base/s$seed/$ds/$E3"; nd="$OUT/near/$base/s$seed/$ds/$E3"; pd="$OUT/primary/$base/s$seed/$ds/$E3"
    mkdir -p "$sd" "$nd" "$pd" || return 2
    for at in RO; do
      arm=$base$at; stem="${ds}_${arm}_vs_${base}_s${seed}"
      [ -s "$OUT/codes/$ds/$E3/${arm}_${ds}_s${seed}.npz" ] && [ -s "$OUT/codes/$ds/$E3/${base}_${ds}_s${seed}.npz" ] || { echo "[roscore] $ds $E3 $arm codes missing"; return 13; }
      timeout --kill-after=60 2400 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$S/sr_score.py" \
        --dataset "$ds" --codes "${arm}_s${seed}=$OUT/codes/$ds/$E3/${arm}_${ds}_s${seed}.npz" --codes "${base}_s${seed}=$OUT/codes/$ds/$E3/${base}_${ds}_s${seed}.npz" \
        --baseline "${base}_s${seed}" --out "$sd/$stem.json" > "$sd/$stem.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] scoring stopped at $ds $base $E3 $arm (rc $rc)"; return 13; }
      timeout --kill-after=60 1200 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I "$R/t2_near.py" --dataset "$ds" \
        --t2 "${arm}_s${seed}=$OUT/codes/$ds/$E3/${arm}_${ds}_s${seed}.npz" --base "${base}_s${seed}=$OUT/codes/$ds/$E3/${base}_${ds}_s${seed}.npz" \
        --score "$sd/$stem.json" --out "$nd/${stem}_near.json" > "$nd/${stem}_near.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] near record failed at $ds $base $E3 $arm (rc $rc)"; return 21; }
      timeout --kill-after=60 1800 env -u PYTHONPATH OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 "$PY" -I "$R/ro_primary.py" \
        --dataset "$ds" --arm "${arm}_s${seed}=$OUT/codes/$ds/$E3/${arm}_${ds}_s${seed}.npz" --base "${base}_s${seed}=$OUT/codes/$ds/$E3/${base}_${ds}_s${seed}.npz" \
        --emb "$EMB" --out "$pd/${stem}_primary.json" > "$pd/${stem}_primary.log" 2>&1
      rc=$?; [ "$rc" -eq 0 ] || { echo "[roscore] primary failed at $ds $base $E3 $arm (rc $rc)"; return 22; }
      echo "[roscore] $ds $base $E3 $arm scored $(date '+%H:%M:%S')"
    done
  done
  # 4. mechanism readouts (descriptive) on the base and the RO arm at P and L
  for rows in "$brows" "$arows"; do
    while IFS=$'\t' read -r -u 3 i name arm at rseed ep epd out tmo thr exp rd ts mo; do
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
    timeout 600 "$PY" -I "$R/ro_seed_table.py" --dataset "$ds" --epoch "$EP" --base "$base" --seed "$seed" --score_dir "$OUT/score/$base/s$seed/$ds/$E3" \
      --near_dir "$OUT/near/$base/s$seed/$ds/$E3" --primary_dir "$OUT/primary/$base/s$seed/$ds/$E3" --verify_dir "$OUT/verify/$ds/$E3" --mech_dir "$OUT/mech/$ds/$E3" \
      --out "$OUT/RO_TABLE_${base}_s${seed}_${ds}_$E3.md" > "$OUT/table_${base}_s${seed}_${ds}_$E3.log" 2>&1 || { echo "[roscore] table $base s$seed $ds $E3 failed"; return 14; }
    echo "[roscore] $ds $base s$seed $E3 table done $(date '+%F %T')"
  done
  return 0
}

pids=(); names=()
for ds in coco nus flickr; do for seed in 43 44; do stream $ds $seed > "$OUT/stream_${ds}_s$seed.log" 2>&1 & pids+=($!); names+=("${ds}_s$seed"); done; done
src=0; fail_s43=0; fail_s44=0; i=0
for p in "${pids[@]}"; do wait "$p"; r=$?; echo "[roscore] stream ${names[$i]} rc=$r"
  if [ "$r" -ne 0 ]; then src=20; case ${names[$i]} in *_s43) fail_s43=1 ;; *_s44) fail_s44=1 ;; esac; fi; i=$((i+1)); done
cat "$OUT"/stream_*.log | grep '^\[roscore\]' | tail -40
# a seed's verdict needs only its own three streams; a failed stream (including a failed base reproduction control or mechanism stream)
# never yields a verdict for that seed (NOT ESTABLISHED) and then no 3-seed summary; the run still exits 20
vrc=0; nver=0
for seed in 43 44; do
  eval "f=\$fail_s$seed"
  if [ "$f" -eq 0 ]; then
    if timeout 600 "$PY" -I "$R/ro_seed_verdict.py" --tables "$OUT" --base CPDXB --seed "$seed" --out "$OUT/RO_VERDICT_CPDXB_s$seed.json" > "$OUT/verdict_s$seed.log" 2>&1; then
      nver=$((nver+1))
    else echo "[roscore] verdict s$seed failed"; vrc=16; fi
  else echo "[roscore] a s$seed stream failed: no s$seed verdict (NOT ESTABLISHED)"; fi
done
if [ "$nver" -eq 2 ]; then
  timeout 600 "$PY" -I "$R/ro_seed_summary.py" --s42 "$V42" --s43 "$OUT/RO_VERDICT_CPDXB_s43.json" --s44 "$OUT/RO_VERDICT_CPDXB_s44.json" \
    --out "$OUT/RO_SEED_SUMMARY_CPDXBRO.json" > "$OUT/summary.log" 2>&1 || { echo "[roscore] 3-seed summary failed"; vrc=16; }
else echo "[roscore] no 3-seed summary: a seed verdict is missing (NOT ESTABLISHED)"; fi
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
