#!/usr/bin/env bash
# T2C runner (PREREGISTRATION_T2C.md + AMEND1). CPU only, no training, validation queries x opt_train gallery only. Two separately cleared
# one-shot modes; no retry; every mode stops at the first failure and keeps every output written so far.
#   smoke  out/smoke1: preflight CURRENT_coco -> t2c_extract (BIOG wrapper) -> t2c_score -> cap -> SMOKE_OK.json (identity record)
#   main   out/run1:   requires out/smoke1/SMOKE_OK.json pass true with the SAME PINS_T2C.txt / manifest / runner sha; preflight of all six
#                      entries -> per entry in the manifest order (CURRENT_coco first): extract -> score -> cap -> t2c_verdict -> PIN after.
#                      The CURRENT_coco extraction npz sha is compared with the smoke's and recorded (observation, not a gate).
# Each extraction runs under stageRA/postbio_score.py --mode BIOG (timeout 3600 s); each scoring timeout 3600 s with 8 workers; verdict 600 s;
# preflight 900 s; output cap 2 GiB per entry (stageMAQ/maq_output_cap.py, never deletes).
# rc: 2 usage, 3 pins broken before, 4 output exists, 5 manifest sha / entry, 6 smoke record missing / failing / foreign (main only),
#     9 a preflight refused (no extraction started), 10 extraction failed, 11 scoring failed (gate or error), 12 pins changed during the run,
#     13 an entry's outputs over the cap or missing (kept), 14 verdict failed
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2C
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
M=$TD/stageMAQ
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
MAN=$T/t2c_manifest.json
MAN_SHA=813b8a71e809971664edcd05126e383dbb2b1c5cb6cd7f0d854bcdcaa72ad0ec
ALL="CURRENT_coco CURRENT_nus CURRENT_flickr CPD_coco CPD_nus CPD_flickr"
MODE=${1:-}
[ $# -eq 1 ] && { [ "$MODE" = smoke ] || [ "$MODE" = main ]; } || { echo "usage: run_t2c.sh smoke|main"; exit 2; }
if [ "$MODE" = smoke ]; then OUT=$T/out/smoke1; ENTRIES="CURRENT_coco"; else OUT=$T/out/run1; ENTRIES=$ALL; fi
[ ! -e $OUT ] || { echo "[t2c] $OUT exists; runs once"; exit 4; }
( cd $T && sha256sum -c --quiet PINS_T2C.txt ) || { echo "[t2c] pins broken"; exit 3; }
[ "$(sha256sum $MAN | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[t2c] manifest sha differs from MAN_SHA"; exit 5; }
[ "$($PY -I -c "import json; print(' '.join(json.load(open('$MAN'))['_order']))")" = "$ALL" ] || { echo "[t2c] manifest order differs"; exit 5; }
PIN_SHA=$(sha256sum $T/PINS_T2C.txt | cut -d' ' -f1)
RUN_SHA=$(sha256sum $T/run_t2c.sh | cut -d' ' -f1)
if [ "$MODE" = main ]; then
  $PY -I -c "
import json, sys
r = json.load(open('$T/out/smoke1/SMOKE_OK.json'))
ok = r.get('pass') is True and r.get('pins_sha256') == '$PIN_SHA' and r.get('manifest_sha256') == '$MAN_SHA' and r.get('runner_sha256') == '$RUN_SHA' and r.get('entry') == 'CURRENT_coco'
sys.exit(0 if ok else 1)" 2>/dev/null || { echo "[t2c] smoke record missing, failing or from another PIN / manifest / runner"; exit 6; }
fi
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONHASHSEED=0
mkdir -p $OUT || exit 4
echo "[t2c] $MODE start $(date '+%F %T %Z') pins $PIN_SHA manifest $MAN_SHA runner $RUN_SHA"
field() { $PY -I -c "import json,sys; e=json.load(open('$MAN'))['$1']; print(e['result_dir'], e['sr_codes'], e['config_pt'], e['config_pt_sha256'])"; }
for e in $ENTRIES; do
  read -r RD NPZ CFG CFGSHA < <(field $e) || exit 5
  [ -n "$CFGSHA" ] && [ -f "$RD/model_state_dict.pth" ] || { echo "[t2c] $e manifest entry broken"; exit 5; }
  t0=$(date +%s)
  ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 900 env -u PYTHONPATH -u POSTBIO_DUMP $PY $TD/stageRA/postbio_score.py --mode BIOG -- \
      $M/maq_extract.py --preflight --result_dir "$RD" --sr_codes "$NPZ" --out $OUT/preflight_$e.json --config_pt "$CFG" --config_sha "$CFGSHA" ) \
      > $OUT/preflight_$e.log 2>&1
  rc=$?
  $PY -I $M/maq_preflight_check.py --rc $rc --log $OUT/preflight_$e.log --record $OUT/preflight_$e.json --manifest $MAN \
      --dataset $e --started $t0 >> $OUT/preflight_$e.log 2>&1 \
    || { echo "[t2c] $e preflight refused (rc=$rc, log $OUT/preflight_$e.log); no extraction started"; exit 9; }
  echo "[t2c] $e preflight ok"
done
for e in $ENTRIES; do
  echo "[t2c] $e extract $(date '+%F %T')"
  ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP $PY $TD/stageRA/postbio_score.py --mode BIOG -- \
      $T/t2c_extract.py --manifest $MAN --manifest_sha $MAN_SHA --entry $e --out $OUT/t2c_$e.npz ) > $OUT/extract_$e.log 2>&1 \
    || { echo "[t2c] $e extraction failed (log $OUT/extract_$e.log)"; exit 10; }
  echo "[t2c] $e score $(date '+%F %T')"
  timeout --kill-after=60 3600 env -u PYTHONPATH $PY -I $T/t2c_score.py --manifest $MAN --manifest_sha $MAN_SHA --entry $e \
      --extract $OUT/t2c_$e.npz --pins $T/PINS_T2C.txt --out $OUT/score_$e.json --workers 8 > $OUT/score_$e.log 2>&1 \
    || { echo "[t2c] $e scoring failed (log $OUT/score_$e.log)"; exit 11; }
  $PY -I $M/maq_output_cap.py --out $OUT/output_cap_$e.json $OUT/t2c_$e.npz $OUT/t2c_$e.json $OUT/score_$e.json $OUT/extract_$e.log \
      $OUT/score_$e.log || { echo "[t2c] $e output over the 2 GiB cap or missing (kept, not deleted)"; exit 13; }
  echo "[t2c] $e ok $(date '+%F %T')"
done
if [ "$MODE" = smoke ]; then
  ( cd $T && sha256sum -c --quiet PINS_T2C.txt ) || { echo "[t2c] pins changed during the run"; exit 12; }
  $PY -I -c "
import json
s = json.load(open('$OUT/score_CURRENT_coco.json')); x = json.load(open('$OUT/t2c_CURRENT_coco.json'))
rec = {'entry': 'CURRENT_coco', 'pass': s.get('pass') is True and all(v is True for v in x['gates'].values()),
       'pins_sha256': '$PIN_SHA', 'manifest_sha256': '$MAN_SHA', 'runner_sha256': '$RUN_SHA', 'extract_npz_sha256': x['npz_sha256'],
       'linearity_max_abs': x['linearity_max_abs'], 'linearity_float32_max_abs_observed': x['linearity_float32_max_abs_observed']}
json.dump(rec, open('$OUT/SMOKE_OK.json', 'w'), indent=1); print(json.dumps(rec))" > $OUT/smoke_ok.log 2>&1 || { echo "[t2c] smoke record not written"; exit 11; }
  echo "[t2c] smoke done $(date '+%F %T %Z')"; exit 0
fi
$PY -I -c "
import json
a = json.load(open('$T/out/smoke1/SMOKE_OK.json'))['extract_npz_sha256']; b = json.load(open('$OUT/t2c_CURRENT_coco.json'))['npz_sha256']
json.dump({'smoke_npz_sha256': a, 'main_npz_sha256': b, 'equal': a == b, 'note': 'observation, not a gate'}, open('$OUT/smoke_vs_main_CURRENT_coco.json', 'w'), indent=1)" || true
timeout --kill-after=30 600 env -u PYTHONPATH $PY -I $T/t2c_verdict.py --scores $OUT --out $OUT/T2C_VERDICT.json > $OUT/verdict.log 2>&1 \
  || { echo "[t2c] verdict failed (log $OUT/verdict.log)"; exit 14; }
( cd $T && sha256sum -c --quiet PINS_T2C.txt ) || { echo "[t2c] pins changed during the run"; exit 12; }
echo "[t2c] main done $(date '+%F %T %Z')"; exit 0
