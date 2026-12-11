#!/usr/bin/env bash
# (2026-12-03) CURT official stage runner: adapted copy of stageROT/official/run_rot_official.sh (diff diffs/run_curt_official_vs_rot.diff).
# PREPARED; runs only after the supervision release and the stageCURT refit's terminal success (cells_ok.json). Phases run in order, each
# once (its output must be absent), each starts with the entry gate (manifest sha + every bound file rehashed + PINS_CURT verify) and
# requires the previous phase's output. No retry, no overwrite; the first failure stops the chain with its rc.
# ACCESS BOUNDARY: the gate rehashes the bytes of official artefacts bound in the manifest (the MSCOCO setting1 test.txt / database.txt,
# stored official records, ROT / CPDT official outputs) -- official access even though no value is parsed. So 'plan', like 'all', belongs to
# the released sequence: curt_verify.py manifest -> curt_verify.py static -> MAN_SHA substitution -> plan -> one 'all'.
# Identity chain (acyclic): PINS_CURT.txt (sources; frozen before any manifest; this runner is NOT in it) <- manifest (binds the PIN sha)
# <- this runner (binds MAN_SHA) <- the prelaunch record (binds this runner's final sha). Nothing under /data is read (curt_verify.no_data).
#   run_curt_official.sh all "G1 G2 G3"  GPU check (index valid, no duplicate, idle) -> static -> encode (seed 42 on G1, 43 on G2, 44 on G3;
#                                        one process per seed) -> score (CPU) -> compare (CPU) -> repro (value reproduction check vs the
#                                        11-05/11-09 record: written whatever the outcome, never gating) -> interp (SR and CS in parallel,
#                                        CPU, ROT's bound CS embedding) -> table
#   run_curt_official.sh plan            no child: resolve and print every argument; its gate + static rehash official bytes (released only)
# rc: 2 usage (also an unknown / duplicate GPU index), 3 gate / PIN / static / unfilled MAN_SHA, 4 output exists, 6 disk, 7 GPU busy or query
#     failed, 8 output cap, 21 encode, 22 score, 23 compare, 29 reproduction check not computable, 26 SR, 27 CS, 28 interp gate, 24 table.
#     The script exits with the failing phase's code (0 only when everything passed). A NOT REPRODUCED seed is an outcome, not a failure.
# Timeouts (s; from the ROT 12-03 run, see the package doc): encode 14400 per process, score 10800, compare 10800, SR 10800, CS 3600,
# each verify / gate 1800; outer timeout in the launch command (21600).
set -u
unset CURT_OFF_TEST
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCURT/official; ST=$T/../../stageT; WT=/home/yschoi/gdna_textdiag
PY="/home/yschoi/.conda/envs/dna_hashing/bin/python -B"; MAN=$T/out/official_manifest.json
MAN_SHA=e5387236f3876b096ab553e3d35e96df845a78d719d0339cda65859579ea10e7   # substituted only in the released sequence, after 'curt_verify.py manifest' and 'curt_verify.py static'
OFF=$T/out/official; KA=120; CAP_MIB=1536; SEEDS=(42 43 44)
TO_ENC=14400; TO_SCORE=10800; TO_CMP=10800; TO_SR=10800; TO_CS=3600; TO_V=1800
EV="env -u PYTHONPATH -u CURT_OFF_TEST PYTHONDONTWRITEBYTECODE=1 GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
cd $WT || exit 90
mf() { $PY -I -c 'import json,sys; m=json.load(open(sys.argv[1])); exec(sys.argv[2])' $MAN "$1"; }
models() { $PY -I -c 'import json,sys; sys.path.insert(0, sys.argv[2]); import curt_verify as V; m=json.load(open(sys.argv[1])); print("\n".join(f"--model\n{n}={d}" for n, d in V.interp_models(m)))' $MAN $T; }
gate() { timeout -k $KA $TO_V $PY -I $T/curt_verify.py entry $MAN $MAN_SHA > /dev/null || { echo "[curt] gate: manifest/files changed"; exit 3; }
  ( cd / && timeout -k $KA $TO_V sha256sum -c --quiet $T/PINS_CURT.txt ) || { echo "[curt] gate: PIN broken"; exit 3; }; echo "[curt] gate OK $(date '+%F %T') ($1)"; }
verify() { timeout -k $KA $TO_V $PY -I $T/curt_verify.py "$1" $MAN $MAN_SHA; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[curt] /home free $fm MiB < 22528"; exit 6; }; }
cap() { local u; u=$(( $(du -sk $OFF | cut -f1) / 1024 )); [ "$u" -le $CAP_MIB ] || { echo "[curt] output $u MiB > cap $CAP_MIB MiB after $1"; exit 8; }; }
gpucheck() { local VALID apps g u; declare -A SEEN   # (stageCURT/run_currf.sh gpuvalid + ROT gpufree) valid index, given once, idle
  VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[curt] GPU index query failed"; exit 7; }
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[curt] GPU query failed"; exit 7; }
  for g in "$@"; do
    [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[curt] not a GPU index: $g"; exit 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[curt] GPU $g given twice"; exit 2; }; SEEN[$g]=1
    u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[curt] GPU $g query failed"; exit 7; }
    echo "$apps" | grep -q "$u" && { echo "[curt] GPU $g busy"; exit 7; }; done; return 0; }
waitall() { local rc=0 p; for p in "$@"; do wait $p || rc=1; done; return $rc; }
mancheck() { [ "$MAN_SHA" != __FILL__ ] || { echo "[curt] MAN_SHA not filled"; exit 3; }; }
static() { gate static; verify static || { echo "[curt] static check FAILED"; exit 3; }; }
encode() { gate encode; [ ! -e $OFF/codes ] || { echo "[curt] $OFF/codes exists"; exit 4; }; floor; gpucheck "$@"; mkdir -p $OFF/codes
  local pids=() i=0 s ep G=("$@")
  for s in "${SEEDS[@]}"; do ep=$(mf "print([t['endpoint'] for t in m['targets'] if t['seed'] == $s][0])") || exit 21
    $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA $TO_ENC $PY $T/remote_test_codes.py --mode encode --runs "$ep" --out_dir $OFF/codes/s$s > $OFF/logs/encode_s$s.log 2>&1 & pids+=($!)
    echo "[curt] encode s$s -> GPU ${G[$i]} pid $! ($(date '+%F %T'))"; i=$((i + 1)); done
  waitall "${pids[@]}" || { echo "[curt] encode failed"; exit 21; }
  verify encode > $OFF/logs/encode_verify.log 2>&1 || { echo "[curt] encode verify FAILED"; exit 21; }; cap encode; echo "[curt] encode OK $(date '+%F %T')"; }
score() { gate score; [ -f $OFF/encode_ok.json ] || exit 22; [ ! -e $OFF/score ] && [ ! -e $OFF/codes/mscoco ] || { echo "[curt] $OFF/score or codes/mscoco exists"; exit 4; }
  mkdir -p $OFF/score $OFF/codes/mscoco; local s cn EPS
  for s in "${SEEDS[@]}"; do cn=$(mf "print([t['code_name'] for t in m['targets'] if t['seed'] == $s][0])") || exit 22   # rename (same fs), bytes re-checked by score
    mv -n -T "$OFF/codes/s$s/$cn" "$OFF/codes/mscoco/$cn" && [ -d "$OFF/codes/mscoco/$cn" ] && [ ! -e "$OFF/codes/s$s/$cn" ] || { echo "[curt] move s$s"; exit 22; }; done
  mapfile -t EPS < <(mf "print('\n'.join(t['endpoint'] for t in m['targets']))"); [ ${#EPS[@]} -eq 3 ] || exit 22
  $EV timeout -k $KA $TO_SCORE $PY $ST/score_test_codes_gf.py --codes_dir $OFF/codes/mscoco --runs "${EPS[@]}" --out $OFF/score/score_mscoco_gf.json --i_have_the_users_go > $OFF/logs/score.log 2>&1 || { echo "[curt] score failed"; exit 22; }
  verify score > $OFF/logs/score_verify.log 2>&1 || { echo "[curt] score verify FAILED"; exit 22; }; cap score; echo "[curt] score OK $(date '+%F %T')"; }
compare() { gate compare; [ -f $OFF/score_ok.json ] || exit 23; [ ! -e $OFF/compare ] || { echo "[curt] $OFF/compare exists"; exit 4; }; mkdir -p $OFF/compare; : > $OFF/compare/no_baselines.txt; local ON
  mapfile -t ON < <(mf "print('\n'.join('$OFF/codes/mscoco/' + t['code_name'] for t in m['targets']))"); [ ${#ON[@]} -eq 3 ] || exit 23
  $EV timeout -k $KA $TO_CMP $PY $ST/terminal_compare.py --ours_on "${ON[@]}" --baselines $OFF/compare/no_baselines.txt --dataset MSCOCO \
    --gf_scores_json $OFF/score/score_mscoco_gf.json --out $OFF/compare/compare_mscoco.json > $OFF/logs/compare.log 2>&1 || { echo "[curt] compare failed"; exit 23; }
  cap compare; echo "[curt] compare OK $(date '+%F %T')"; }
repro() { gate repro; [ -f $OFF/compare/compare_mscoco.json ] || exit 29; [ ! -e $OFF/repro ] || { echo "[curt] $OFF/repro exists"; exit 4; }
  verify repro > $OFF/logs/repro.log 2>&1 || { echo "[curt] value reproduction check not computable"; exit 29; }
  echo "[curt] value reproduction check written (recorded outcome, not a gate): $(tail -1 $OFF/logs/repro.log) $(date '+%F %T')"; }
interp() { gate interp; [ -f $OFF/repro/value_reproduction.json ] || exit 26; [ ! -e $OFF/interp ] || { echo "[curt] $OFF/interp exists"; exit 4; }
  floor; mkdir -p $OFF/interp; local MA EMB p1 p2 r1=0 r2=0
  mapfile -t MA < <(models); [ ${#MA[@]} -eq 8 ] || { echo "[curt] model list"; exit 26; }
  EMB=$(mf "print(m['reference']['emb'])") || exit 27
  $EV timeout -k $KA $TO_SR $PY -I $T/curt_interp.py sr --ds coco --pop official --released "${MA[@]}" --out $OFF/interp/sr_coco.json > $OFF/logs/sr_coco.log 2>&1 & p1=$!
  $EV timeout -k $KA $TO_CS $PY -I $T/curt_interp.py cs --pop official --released --emb "$EMB" "${MA[@]}" --oracle --out $OFF/interp/cs_coco.json > $OFF/logs/cs_coco.log 2>&1 & p2=$!
  wait $p1 || r1=1; wait $p2 || r2=1
  [ $r1 -eq 0 ] || { echo "[curt] SR failed"; exit 26; }; [ $r2 -eq 0 ] || { echo "[curt] CS failed"; exit 27; }
  verify interp > $OFF/logs/interp_verify.log 2>&1 || { echo "[curt] interp verify FAILED"; exit 28; }; cap interp; echo "[curt] interp OK $(date '+%F %T')"; }
table() { gate table; [ -f $OFF/interp_ok.json ] || exit 24; $EV timeout -k $KA $TO_V $PY -I $T/curt_table.py > $OFF/logs/table.log 2>&1 || { echo "[curt] table failed"; exit 24; }
  echo "[curt] table OK $(date '+%F %T')"; }
plan() {  # no child: resolve and print every argument the phases would use; the gate / static rehash official bytes (released sequence only)
  gate plan; verify static || exit 3; local s
  for s in "${SEEDS[@]}"; do echo "encode s$s: $(mf "print([t['endpoint'] for t in m['targets'] if t['seed'] == $s][0])") -> $OFF/codes/s$s"; done
  echo "score: $(mf "print(' '.join(t['code_name'] for t in m['targets']))")"
  echo "interp models:"; models | grep -v -- '--model' | sed 's/^/  /'; echo "CS embedding: $(mf "print(m['reference']['emb'])")"
  echo "[curt] plan OK"; }
case ${1:-} in
plan) mancheck; plan;;
all) read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  gpucheck "${G[@]}"; mancheck
  [ ! -e $OFF ] || { echo "[curt] $OFF exists; the stage runs once"; exit 4; }
  echo "[curt] start $(date '+%F %T')"; static; mkdir -p $OFF/logs; encode "${G[@]}"; score; compare; repro; interp; table
  ( cd / && sha256sum -c --quiet $T/PINS_CURT.txt ) && echo "[curt] post PIN OK" || { echo "[curt] post PIN broken"; exit 3; }
  echo "[curt] all OK $(date '+%F %T')";;
*) echo "usage: run_curt_official.sh all \"G1 G2 G3\" | plan"; exit 2;;
esac
