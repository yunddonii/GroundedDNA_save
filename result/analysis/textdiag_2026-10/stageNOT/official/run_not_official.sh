#!/usr/bin/env bash
# (2026-12-03) NOT official stage runner (pattern: stageROT/official/run_rot_official.sh). PREPARED; runs only after a supervision release
# line for this exact package AND the NOT training run's terminal success (18 bound endpoints). Phases run in order, each once (its output
# must be absent), each starts with the entry gate (manifest sha + every bound file rehashed + PINS_NOT verify); the next phase needs the
# previous <phase>_ok.json. No retry, no overwrite; the first failure stops the chain with its rc.
# ACCESS BOUNDARY: features opens the six setting1 test.txt / database.txt lists and the official images (remote copy); manifest building
# and every gate hash stored official codes / records. All of it belongs to the released sequence:
#   not_official_verify.py manifest -> substitute MAN_SHA below -> run_not_official.sh plan -> one run_not_official.sh all "G1 G2 G3".
# Identity chain (acyclic): PINS_NOT.txt (sources; this runner is NOT in it) <- manifest (binds the PIN sha) <- this runner (MAN_SHA).
#   run_not_official.sh all "G1 G2 G3"   static -> pc (G1 COCO, G2 NUS, G3 Flickr; training rows only) -> features (same GPUs; official
#                                        rows, remote images) -> encode (same GPUs) -> gf (CPU, apply_gf.py unchanged) -> score (CPU,
#                                        terminal_compare.score unchanged; replay gate first) -> table (CPU) -> post PIN
#   run_not_official.sh plan             no child: gate + preflight, print every argument (gate = official access: released sequence)
# rc: 2 usage, 3 gate / PIN / preflight / unfilled MAN_SHA, 4 output exists, 6 /home free < 22 GiB, 7 GPU busy, 8 output cap (4 GiB),
#     20 pc (a FAILED positive control stops here), 21 features, 22 encode, 23 gf, 24 score, 25 table.
# Inner timeouts (seconds; basis in NOT_OFFICIAL_PACKAGE_20261203.md section 6): pc 1800; features MSCOCO 14400, NUSWIDE 18000, Flickr25k
# 7200; encode 3600; apply_gf 1800 per endpoint (6 in sequence per dataset); score 10800; table 600. Outer timeout in the launch command.
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNOT/official
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; MAN=$T/out/official_manifest.json
MAN_SHA=b90c089bf81970aec87d0b58524f333bc840315621f1af9c6b6195e39c1900c6   # substituted only in the released sequence, after 'not_official_verify.py manifest'
OFF=$T/out/official; KA=120; CAP_MIB=4096
APPLY_GF=/home/yschoi/gdna_native_dev/native/apply_gf.py
EV="env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GDNA_NATIVE_DNA_BASES=15"
DSS=(MSCOCO NUSWIDE Flickr25k); FTO=(14400 18000 7200)
cd / || exit 90
mf() { $PY -B -I -c 'import json,sys; m=json.load(open(sys.argv[1])); exec(sys.argv[2])' $MAN "$1"; }
gate() { $PY -B -I $T/not_official_verify.py entry $MAN $MAN_SHA > /dev/null || { echo "[not] gate: manifest/files changed"; exit 3; }
  ( cd / && sha256sum -c --quiet $T/PINS_NOT.txt ) || { echo "[not] gate: PIN broken"; exit 3; }; echo "[not] gate OK $(date '+%F %T') ($1)"; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[not] /home free $fm MiB < 22528"; exit 6; }; }
cap() { local u; u=$(( $(du -sk $OFF | cut -f1) / 1024 )); [ "$u" -le $CAP_MIB ] || { echo "[not] output $u MiB > cap $CAP_MIB MiB after $1"; exit 8; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[not] GPU query failed"; exit 7; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[not] GPU $g query failed"; exit 7; }
    echo "$apps" | grep -q "$u" && { echo "[not] GPU $g busy"; exit 7; }; done; }
waitall() { local rc=0 p; for p in "$@"; do wait $p || rc=1; done; return $rc; }
[ "$MAN_SHA" != __FILL__ ] || { echo "[not] MAN_SHA not filled"; exit 3; }
static() { gate static; $PY -B -I $T/not_official_verify.py preflight $MAN $MAN_SHA || { echo "[not] preflight FAILED"; exit 3; }; }
pc() { gate pc; [ ! -e $OFF/pc ] || { echo "[not] $OFF/pc exists"; exit 4; }; floor; gpufree "$@"; mkdir -p $OFF/pc; local G=("$@") pids=() i
  for i in 0 1 2; do $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA 1800 $PY -B $T/not_features.py pc --dataset ${DSS[$i]} \
      --out $OFF/pc/pc_${DSS[$i]}.json > $OFF/logs/pc_${DSS[$i]}.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[not] feature positive control FAILED or did not finish"; exit 20; }; echo "[not] pc OK $(date '+%F %T')"; }
features() { gate features; [ -d $OFF/pc ] || exit 21; [ ! -e $OFF/features ] || { echo "[not] $OFF/features exists"; exit 4; }; floor; gpufree "$@"
  mkdir -p $OFF/features; local G=("$@") pids=() i
  for i in 0 1 2; do $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA ${FTO[$i]} $PY -B $T/not_features.py official --dataset ${DSS[$i]} \
      --pc $OFF/pc/pc_${DSS[$i]}.json --out_dir $OFF/features/${DSS[$i]} > $OFF/logs/features_${DSS[$i]}.log 2>&1 & pids+=($!)
    echo "[not] features ${DSS[$i]} -> GPU ${G[$i]} pid $! ($(date '+%F %T'))"; done
  waitall "${pids[@]}" || { echo "[not] features failed"; exit 21; }
  $PY -B -I $T/not_official_verify.py features $MAN $MAN_SHA > $OFF/logs/features_verify.log 2>&1 || { echo "[not] features verify FAILED"; exit 21; }
  cap features; echo "[not] features OK $(date '+%F %T')"; }
encode() { gate encode; [ -f $OFF/features_ok.json ] || exit 22; [ ! -e $OFF/codes ] || { echo "[not] $OFF/codes exists"; exit 4; }; floor; gpufree "$@"
  mkdir -p $OFF/codes; local G=("$@") pids=() i
  for i in 0 1 2; do $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA 3600 $PY -B $T/not_encode.py --manifest $MAN --man-sha $MAN_SHA \
      --dataset ${DSS[$i]} --features $OFF/features/${DSS[$i]} --out_dir $OFF/codes/${DSS[$i]} > $OFF/logs/encode_${DSS[$i]}.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[not] encode failed"; exit 22; }
  $PY -B -I $T/not_official_verify.py encode $MAN $MAN_SHA > $OFF/logs/encode_verify.log 2>&1 || { echo "[not] encode verify FAILED"; exit 22; }
  cap encode; echo "[not] encode OK $(date '+%F %T')"; }
gf() { gate gf; [ -f $OFF/encode_ok.json ] || exit 23; local pids=() d
  for d in "${DSS[@]}"; do
    mapfile -t TAGS < <(mf "print('\n'.join(e['run_tag'] for e in m['endpoints']['$d']))")
    [ ${#TAGS[@]} -eq 6 ] || { echo "[not] $d: ${#TAGS[@]} endpoints"; exit 23; }
    ( for t in "${TAGS[@]}"; do c=$OFF/codes/$d/$t; [ ! -e $c/raw_gf.npz ] || exit 4
        $EV timeout -k $KA 1800 $PY -B $APPLY_GF --codes $c/raw.npz --out $c/raw_gf.npz >> $OFF/logs/gf_$d.log 2>&1 || exit 1; done ) & pids+=($!); done
  waitall "${pids[@]}" || { echo "[not] apply_gf failed"; exit 23; }
  $PY -B -I $T/not_official_verify.py gf $MAN $MAN_SHA > $OFF/logs/gf_verify.log 2>&1 || { echo "[not] gf verify FAILED"; exit 23; }
  cap gf; echo "[not] gf OK $(date '+%F %T')"; }
score() { gate score; [ -f $OFF/gf_ok.json ] || exit 24; [ ! -e $OFF/score ] || { echo "[not] $OFF/score exists"; exit 4; }; mkdir -p $OFF/score; local pids=() d
  for d in "${DSS[@]}"; do $EV CUDA_VISIBLE_DEVICES= timeout -k $KA 10800 $PY -B $T/not_score.py --manifest $MAN --man-sha $MAN_SHA --dataset $d \
      --codes $OFF/codes/$d --out $OFF/score/score_$d.json > $OFF/logs/score_$d.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[not] score failed (scorer identity / replay / rows: see logs)"; exit 24; }
  $PY -B -I $T/not_official_verify.py score $MAN $MAN_SHA > $OFF/logs/score_verify.log 2>&1 || { echo "[not] score verify FAILED"; exit 24; }
  cap score; echo "[not] score OK $(date '+%F %T')"; }
table() { gate table; [ -f $OFF/score_ok.json ] || exit 25; $EV timeout -k $KA 600 $PY -B $T/not_table.py --manifest $MAN --man-sha $MAN_SHA \
    --score-dir $OFF/score --out-prefix $OFF/NOT_TABLE > $OFF/logs/table.log 2>&1 || { echo "[not] table failed"; exit 25; }; echo "[not] table OK $(date '+%F %T')"; }
plan() { gate plan; $PY -B -I $T/not_official_verify.py preflight $MAN $MAN_SHA || exit 3
  for d in "${DSS[@]}"; do echo "$d: $(mf "print(len(m['endpoints']['$d']), 'endpoints;', m['references']['$d']['n_query'], 'query /', m['references']['$d']['n_db'], 'db')")"
    mf "print('\n'.join('  ' + e['run_tag'] + ' epoch ' + str(e['epoch']) + ' ' + e['checkpoint_sha256'][:12] for e in m['endpoints']['$d']))"; done
  echo "[not] plan OK"; }
case ${1:-} in
plan) plan;;
all) read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  [ "${G[0]}" != "${G[1]}" ] && [ "${G[0]}" != "${G[2]}" ] && [ "${G[1]}" != "${G[2]}" ] || { echo "3 distinct GPUs"; exit 2; }
  [ ! -e $OFF ] || { echo "[not] $OFF exists; the stage runs once"; exit 4; }
  echo "[not] start $(date '+%F %T')"; static; mkdir -p $OFF/logs; pc "${G[@]}"; features "${G[@]}"; encode "${G[@]}"; gf; score; table
  ( cd / && sha256sum -c --quiet $T/PINS_NOT.txt ) && echo "[not] post PIN OK" || { echo "[not] post PIN broken"; exit 3; }
  echo "[not] all OK $(date '+%F %T')";;
*) echo "usage: run_not_official.sh all \"G1 G2 G3\" | plan"; exit 2;;
esac
