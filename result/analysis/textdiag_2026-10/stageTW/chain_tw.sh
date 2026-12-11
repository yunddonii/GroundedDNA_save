#!/usr/bin/env bash
# TW chain (PREREGISTRATION_TW.md section 4): the ONE attempt of stage TW. Each step starts only if the previous step returned 0; no
# step is retried, nothing is deleted or overwritten (every step refuses an existing output). Inner tools carry their own per-job
# timeouts; the outer timeouts below are the intended total walltime budget of each step (not a bound above the sum of all inner
# maxima; wording corrected 12-10 before any run, values unchanged).
#   chain_tw.sh "Gs" "G0 G1 G2 G3 G4 G5" "P0 P1 P2"
#     1 smoke   run_tw.sh smoke "Gs"            BU0TW Flickr s42 stop 1 -> check_tw smoke -> out/smoke/SMOKE_OK.json        (outer 3600 s)
#     2 cells   run_tw.sh cells "G0..G5"        9 BU0TW cells -> check_tw cells -> CELLS_OK.json -> table_tw (layer 1)  (outer 21600 s)
#     3 probe   probe/run_probe_tw.sh "P0 P1 P2" 36 checkpoints (BU0 + BU0TW), routes D / T -> probe_table (layer 2)    (outer 25200 s)
#     4 SR manifest  sr/tw_sr_manifest.py (needs the new checkpoints)                                               (outer 1800 s)
#     5 SR pins      sr/make_tw_sr_pins.py (PINS_TWSR.txt / .json; records manifest_sha256)                         (outer 1800 s)
#     6 SR run       sr/run_tw_sr.sh  BU0 bridge + BU0TW extraction, F3 scoring, near, tables, D-a (CPU); log + rc in sr/ (outer 36000 s)
#     7 SR report    sr/tw_sr_results.py sr/TW_SR_RESULTS_20261210                                                  (outer 1800 s)
# rc: 2 usage; 30 + step number on the first failing step (31 smoke, 32 cells, 33 probe, 34 manifest, 35 SR pins, 36 SR run, 37 report).
set -uo pipefail
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
[ $# -eq 3 ] || { echo "usage: chain_tw.sh \"Gs\" \"G0 .. G5\" \"P0 P1 P2\""; exit 2; }
run() {  # run <step no> <label> <outer timeout s> <command...>
  local n=$1 lab=$2 t=$3 rc; shift 3
  echo "[chain] step $n $lab start $(date '+%F %T %Z')"
  timeout --kill-after=120 "$t" "$@"; rc=$?
  echo "[chain] step $n $lab rc=$rc $(date '+%F %T %Z')"
  [ $rc -eq 0 ] || { echo "[chain] stopped at step $n ($lab); later steps not started"; exit $((30 + n)); }
}
echo "[chain] TW chain start $(date '+%F %T %Z'); chain sha $(sha256sum "$0" | cut -c1-64)"
run 1 smoke 3600 bash $L/run_tw.sh smoke "$1"
run 2 cells 21600 bash $L/run_tw.sh cells "$2"
run 3 probe 25200 bash $L/probe/run_probe_tw.sh "$3"
run 4 sr_manifest 1800 $PY -I -B $L/sr/tw_sr_manifest.py --out $L/sr/tw_sr_manifest.json
run 5 sr_pins 1800 $PY -I -B $L/sr/make_tw_sr_pins.py
echo "[chain] step 6 sr_run start $(date '+%F %T %Z') (log sr/run_tw_sr.log)"
timeout --kill-after=120 36000 bash $L/sr/run_tw_sr.sh > $L/sr/run_tw_sr.log 2>&1; rc=$?
echo "$rc" > $L/sr/run_tw_sr.rc
echo "[chain] step 6 sr_run rc=$rc $(date '+%F %T %Z')"; tail -15 $L/sr/run_tw_sr.log
[ $rc -eq 0 ] || { echo "[chain] stopped at step 6 (sr_run)"; exit 36; }
run 7 sr_report 1800 $PY -I -B $L/sr/tw_sr_results.py $L/sr/TW_SR_RESULTS_20261210
echo "[chain] TW chain done $(date '+%F %T %Z')"
exit 0
