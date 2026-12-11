#!/usr/bin/env bash
# T2CT gate-1 runner (2026-11-29; PREREGISTRATION_T2CT 74d5679a §3 + AMEND1 05b334da). NOT run: submitted for review.
# Usage (from tmux via tmux_run.sh): run_t2ct_gate1.sh "G_OFF G_MECH"   two distinct real, idle GPU indices
#   preflight : out/gate1 absent, PINS_T2CT_GATE1.txt verified, gen_t2ct.py --check, the two run dirs absent, /home free >= 20000 MiB,
#               GPU indices valid / distinct / idle (a failed query is a failure), the 11-24 CPD Flickr s42 reference files present
#   cells     : G-off (flag omitted) and G-mech (--codon_input_mix top2_weighted), Flickr CPD s42 epochs 0-4, in parallel, one per GPU,
#               timeout 3600 s each (kill-after 60); both must end rc 0
#   gates     : check_t2ct.py run goff -> run gmech -> check_t2ct.py goff (prefix gate vs the reference)
#               -> SR extraction of the G-mech e004 (stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py, CPU, 8 threads,
#                  POSTBIO_DUMP = the extraction's raw codes; timeout 3600) -> gmech_harness.py (CPU, timeout 3600)
#               -> size caps (each run dir <= 2 GiB, out/gate1 <= 1 GiB; a failed measurement is a failure) -> PIN after
#               -> out/gate1/GATE1_OK.json (identities of every input and output)
# Time limits (every stage bounded; worst case about 5.6 h, typical estimate 10-15 min): construction check 600 s, each PIN check 1800 s,
# df 60 s, two cells 3600 s (+60 kill) in parallel, three checkers 900 s each, SR extraction 3600 s (+60), harness 3600 s (+60), three du
# 600 s each, record 300 s. Launch it under an outer limit as well: tmux_run.sh <name> timeout --kill-after=120 21600 bash run_t2ct_gate1.sh "..".
# Runs once (out/gate1 must be absent); stops at the FIRST failure; never retries, never overwrites, never deletes.
# rc: 2 usage, 3 pins, 4 output / run dir exists, 5 construction / reference, 6 disk, 7 GPU busy / query failed, 10 a cell failed,
#     11 run checks failed, 12 pins changed during the run, 13 size cap exceeded / not measurable, 15 G-off gate failed,
#     16 SR extraction failed, 17 G-mech harness failed, 18 record not written
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
WT=/home/yschoi/gdna_textdiag
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
TRAIN_PY=$PYB/python
SR_PY=$PYB/python
HARNESS_PY=$PYB/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
SUF=+bs+64+e+60+proj_lr+0.001
RREF=/home/yschoi/GroundedDNA/result     # reference root (read only); R is the output root of the new runs
REF=$RREF/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42$SUF
TCXA=$RREF/261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42$SUF/args.txt
PINS=$T/PINS_T2CT_GATE1.txt
OUT=$T/out/gate1
CAP_RUN=2147483648; CAP_OUT=1073741824
TOFF=td1_flickr_V6fK64apG0PSCPDT2OFF_N4_s42; TMECH=td1_flickr_V6fK64apG0PSCPDT2MECH_N4_s42
pins() { ( cd $T && timeout --kill-after=30 1800 sha256sum -c --quiet $PINS ) || { echo "[t2ct-g1] pins broken (or the check timed out)"; return 1; }; }
floor() { local dfo dfrc fm; dfo=$(timeout 60 df -k --output=avail /home); dfrc=$?   # (supervision ea G1-DF-STATUS) df's own status
  [ "$dfrc" -eq 0 ] || { echo "[t2ct-g1] df failed (rc $dfrc)"; return 1; }
  fm=$(printf '%s\n' "$dfo" | tail -1 | tr -d ' ')
  [[ "$fm" =~ ^[0-9]+$ ]] || { echo "[t2ct-g1] df value '$fm' not numeric"; return 1; }
  [ $((fm / 1024)) -ge 20000 ] || { echo "[t2ct-g1] /home free $((fm / 1024)) MiB < 20000"; return 1; }; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[t2ct-g1] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[t2ct-g1] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[t2ct-g1] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[t2ct-g1] GPU query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[t2ct-g1] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[t2ct-g1] GPU $g busy"; return 1; }; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[t2ct-g1] a run dir for $t exists"; return 1; }; done; }
onedir() { local m; mapfile -t m < <(ls -d $R/*_$1$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[t2ct-g1] run dir for $1: ${#m[@]}" >&2; return 1; }; echo "${m[0]}"; }
size_ok() { local p=$1 cap=$2 out rc b; out=$(timeout --kill-after=30 600 du -sb -- "$p"); rc=$?; b=$(printf '%s' "$out" | cut -f1)
  [ $rc -eq 0 ] && [[ "$b" =~ ^[0-9]+$ ]] || { echo "[t2ct-g1] size of $p not measurable (du rc $rc, '$b')"; return 1; }
  echo "[t2ct-g1] size $p = $b B (cap $cap)"; [ "$b" -le "$cap" ] || { echo "[t2ct-g1] $p over the cap (kept)"; return 1; }; }
# cell <gpu> <tag> <timeout s>
cell() { local g=$1 t=$2 tmo=$3 CMD rc; CMD=$(cat $T/cmds/$t.cmd) || return 1
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd $WT; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $TRAIN_PY ${CMD#python }; rc=$?
    echo "rc=$rc"; date; exit "$rc" ) > $OUT/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $OUT/cells.txt; echo "[t2ct-g1] $t rc=$rc $(date '+%F %T')"; return "$rc"; }

ARG=${1:-}; [ $# -eq 1 ] || { echo "usage: run_t2ct_gate1.sh \"G_OFF G_MECH\""; exit 2; }
read -ra G <<< "$ARG"; [ ${#G[@]} -eq 2 ] || { echo "give exactly 2 GPUs"; exit 2; }
[ ! -e $OUT ] || { echo "[t2ct-g1] $OUT exists; runs once"; exit 4; }
pins || exit 3
( cd $T && timeout --kill-after=30 600 env GDNA_NUM_SEMANTIC_PARTS=5 $PY -I gen_t2ct.py --check > /dev/null ) || { echo "[t2ct-g1] construction check failed"; exit 5; }
for f in args.txt log.csv epoch_ckpt/e004/model_state_dict.pth epoch_ckpt/e004/model_state_dict.pth.runtime.json; do
  [ -f "$REF/$f" ] || { echo "[t2ct-g1] reference file missing: $REF/$f"; exit 5; }; done
[ -f "$TCXA" ] || { echo "[t2ct-g1] TCX BASE args missing: $TCXA"; exit 5; }
nodir $TOFF $TMECH || exit 4
floor || exit 6
gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
gpufree "${G[@]}" || exit 7
mkdir -p $OUT || exit 4
cp $PINS $OUT/PINS_at_start.txt || exit 4
START_PIN_SHA=$(sha256sum $PINS | cut -c1-64) && [ "$(sha256sum $OUT/PINS_at_start.txt | cut -c1-64)" = "$START_PIN_SHA" ] || { echo "[t2ct-g1] start PIN copy failed"; exit 4; }
echo "[t2ct-g1] start $(date '+%F %T %Z'); pins $(sha256sum $PINS | cut -c1-64); runner $(sha256sum $0 | cut -c1-64); G-off GPU ${G[0]}, G-mech GPU ${G[1]}"
( cell ${G[0]} $TOFF 3600 ) & p1=$!
( cell ${G[1]} $TMECH 3600 ) & p2=$!
wait $p1; c1=$?; wait $p2; c2=$?
[ $c1 -eq 0 ] && [ $c2 -eq 0 ] || { echo "[t2ct-g1] cell rc G-off=$c1 G-mech=$c2; no gate read"; exit 10; }
ROFF=$(onedir $TOFF) && RMECH=$(onedir $TMECH) || exit 11
timeout --kill-after=30 900 $PY -I $T/check_t2ct.py run --which goff --logdir $OUT --res $R --wt_res $WR --ref_run "$REF" --tcx_args "$TCXA" --out $OUT/run_goff.json > $OUT/run_goff.log 2>&1 || { echo "[t2ct-g1] G-off run checks failed"; exit 11; }
timeout --kill-after=30 900 $PY -I $T/check_t2ct.py run --which gmech --logdir $OUT --res $R --wt_res $WR --ref_run "$REF" --tcx_args "$TCXA" --out $OUT/run_gmech.json > $OUT/run_gmech.log 2>&1 || { echo "[t2ct-g1] G-mech run checks failed"; exit 11; }
timeout --kill-after=30 900 $PY -I $T/check_t2ct.py goff --new "$ROFF" --ref "$REF" --out $OUT/goff_gate.json > $OUT/goff_gate.log 2>&1 || { echo "[t2ct-g1] G-off gate FAILED"; exit 15; }
echo "[t2ct-g1] G-off gate pass; SR extraction of the G-mech e004 $(date '+%F %T')"
( cd $TD && timeout --kill-after=60 3600 env -u PYTHONPATH POSTBIO_DUMP=$OUT/gmech_sr_raw_dump.npy OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    $SR_PY stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py --result_dir "$RMECH/epoch_ckpt/e004" --out $OUT/gmech_sr_e004.npz ) \
    > $OUT/gmech_sr_e004.log 2>&1 || { echo "[t2ct-g1] SR extraction failed"; exit 16; }
[ -s $OUT/gmech_sr_raw_dump.npy ] && [ -s $OUT/gmech_sr_e004.npz ] || { echo "[t2ct-g1] SR extraction left no npz / dump"; exit 16; }
echo "[t2ct-g1] G-mech harness $(date '+%F %T')"
( cd $WT && timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= \
    GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $HARNESS_PY $T/gmech_harness.py --run "$RMECH" \
    --cmd $T/cmds/$TMECH.cmd --sr_npz $OUT/gmech_sr_e004.npz --sr_dump $OUT/gmech_sr_raw_dump.npy --old_args "$REF/args.txt" \
    --pins $PINS --out $OUT/gmech_harness.json ) > $OUT/gmech_harness.log 2>&1 || { echo "[t2ct-g1] G-mech harness FAILED"; exit 17; }
size_ok "$ROFF" $CAP_RUN && size_ok "$RMECH" $CAP_RUN && size_ok $OUT $CAP_OUT || exit 13
# (supervision ea G1-START-PIN) the canonical PIN must be the very file the run started with, BEFORE its content is re-checked
[ "$(sha256sum $PINS | cut -c1-64)" = "$START_PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[t2ct-g1] the PIN file changed during the run"; exit 12; }
pins || exit 12
timeout --kill-after=30 300 $PY -I - "$OUT" "$PINS" "$0" "$ROFF" "$RMECH" "$START_PIN_SHA" > $OUT/GATE1_OK.log 2>&1 <<'PYEOF' || { echo "[t2ct-g1] record not written"; exit 18; }
import hashlib, json, os, sys
out, pins, runner, roff, rmech, start_pin = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
g = {k: json.load(open(os.path.join(out, k + ".json"))) for k in ("run_goff", "run_gmech", "goff_gate", "gmech_harness")}
rec = {"gate1": "T2CT G-off + G-mech", "pass": all(v.get("pass") is True for v in g.values()),
       "pins_sha256": sha(pins), "start_pins_sha256": start_pin, "pins_at_start_copy_sha256": sha(os.path.join(out, "PINS_at_start.txt")),
       "runner_sha256": sha(runner),
       "goff_run": roff, "gmech_run": rmech,
       "goff_e004_sha256": sha(os.path.join(roff, "epoch_ckpt", "e004", "model_state_dict.pth")),
       "gmech_e004_sha256": sha(os.path.join(rmech, "epoch_ckpt", "e004", "model_state_dict.pth")),
       "files": {k: sha(os.path.join(out, k + ".json")) for k in g},
       "sr_npz_sha256": sha(os.path.join(out, "gmech_sr_e004.npz")), "sr_dump_sha256": sha(os.path.join(out, "gmech_sr_raw_dump.npy"))}
assert rec["pass"], "a gate JSON is not pass"
assert rec["pins_sha256"] == start_pin == rec["pins_at_start_copy_sha256"], "PIN identity differs from the start"
json.dump(rec, open(os.path.join(out, "GATE1_OK.json"), "x"), indent=1)
print(json.dumps(rec))
PYEOF
echo "[t2ct-g1] gate1 ok $(date '+%F %T %Z')"; exit 0
