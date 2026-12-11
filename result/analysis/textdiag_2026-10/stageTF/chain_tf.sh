#!/usr/bin/env bash
# TF chain (PREREGISTRATION_TF.md section 5): the ONE attempt of stage TF round 1. Derived from stageTW/chain_tw.sh (no probe step: the
# layer-2 probe is not run in TF). Each step starts only if the previous step returned 0; no step is retried, nothing is deleted or
# overwritten (every step refuses an existing output). Inner tools carry their own per-job timeouts; the outer timeouts below are the
# intended total walltime budget of each step (not a bound above the sum of all inner maxima).
#   chain_tf.sh "Ga Gb" "G0 G1 G2 G3 G4 G5"
#     1 smoke   run_tf.sh smoke "Ga Gb"   BU0TFS + BU0TFD Flickr s42 stop 1 -> check_tf smoke -> out/smoke/SMOKE_OK.json        (outer 3600 s)
#     2 cells   run_tf.sh cells "G0..G5"  18 cells -> check_tf cells -> caps -> PIN verify -> CELLS_OK.json -> table_tf (layer 1) (outer 25200 s)
#     3 SR manifest  sr/tf_sr_manifest.py (54 entries; needs the new checkpoints)                                         (outer 1800 s)
#     4 SR pins      sr/make_tf_sr_pins.py (PINS_TFSR.txt / .json; records manifest_sha256)                               (outer 1800 s)
#     5 SR run       sr/run_tf_sr.sh  BU0 bridge + arm extraction, v2.2 scoring in the sandbox, contract checks, pair recount,
#                    D-a (CPU); log + rc in sr/                                                                           (outer 36000 s)
#     6 SR report    sr/tf_results.py -> sr/TF_RESULTS_<date of the step>.json / .md (rule, choice, sensitivity, curve)     (outer 1800 s)
# rc: 2 usage; 30 + step number on the first failing step (31 smoke, 32 cells, 33 manifest, 34 SR pins, 35 SR run, 36 report).
set -uo pipefail
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
[ $# -eq 2 ] || { echo "usage: chain_tf.sh \"Ga Gb\" \"G0 .. G5\""; exit 2; }
run() {  # run <step no> <label> <outer timeout s> <command...>
  local n=$1 lab=$2 t=$3 rc; shift 3
  echo "[chain] step $n $lab start $(date '+%F %T %Z')"
  timeout --kill-after=120 "$t" "$@"; rc=$?
  echo "[chain] step $n $lab rc=$rc $(date '+%F %T %Z')"
  [ $rc -eq 0 ] || { echo "[chain] stopped at step $n ($lab); later steps not started"; exit $((30 + n)); }
}
echo "[chain] TF chain start $(date '+%F %T %Z'); chain sha $(sha256sum "$0" | cut -c1-64)"
run 1 smoke 3600 bash $L/run_tf.sh smoke "$1"
run 2 cells 25200 bash $L/run_tf.sh cells "$2"
run 3 sr_manifest 1800 $PY -I -B $L/sr/tf_sr_manifest.py --out $L/sr/tf_sr_manifest.json
run 4 sr_pins 1800 $PY -I -B $L/sr/make_tf_sr_pins.py
echo "[chain] step 5 sr_run start $(date '+%F %T %Z') (log sr/run_tf_sr.log)"
timeout --kill-after=120 36000 bash $L/sr/run_tf_sr.sh > $L/sr/run_tf_sr.log 2>&1; rc=$?
echo "$rc" > $L/sr/run_tf_sr.rc
echo "[chain] step 5 sr_run rc=$rc $(date '+%F %T %Z')"; tail -15 $L/sr/run_tf_sr.log
[ $rc -eq 0 ] || { echo "[chain] stopped at step 5 (sr_run)"; exit 35; }
D=$(date '+%Y%m%d')
run 6 sr_report 1800 $PY -I -B $L/sr/tf_results.py --table $L/out/table/TABLE_TF.json --out_json $L/sr/TF_RESULTS_$D.json --out_md $L/sr/TF_RESULTS_$D.md
echo "[chain] TF chain done $(date '+%F %T %Z')"
exit 0
