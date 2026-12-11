#!/usr/bin/env bash
# TE chain (PREREGISTRATION_TE.md section 5): the ONE attempt of stage TE round 1. Derived from stageTF/chain_tf.sh (diff kept in
# chain_te_vs_tf.diff). Each step starts only if the previous step returned 0; no step is retried, nothing is deleted or overwritten
# (every step refuses an existing output). Inner tools carry their own per-job timeouts; the outer timeouts below are the intended total
# walltime budget of each step (not a bound above the sum of all inner maxima).
#   chain_te.sh "Ga Gb Gc Gd" "G0 G1 G2 G3 G4 G5"
#     1 smoke   run_te.sh smoke "Ga..Gd"  4 arms Flickr s42 stop 1 -> check_te smoke -> out/smoke/SMOKE_OK.json                   (outer 3600 s)
#     2 cells   run_te.sh cells "G0..G5"  36 cells (lane = 2 queues) -> check_te cells -> caps -> PIN verify -> CELLS_OK.json -> table_te
#                                                                                                                             (outer 39600 s)
#     3 SR manifest  sr/te_sr_manifest.py (90 entries; needs the new checkpoints)                                         (outer 1800 s)
#     4 SR pins      sr/make_te_sr_pins.py (PINS_TESR.txt / .json; records manifest_sha256)                               (outer 1800 s)
#     5 SR run       sr/run_te_sr.sh  BU0 bridge + arm extraction, v2.2 scoring in the sandbox, contract checks, pair recount,
#                    D-a (CPU); log + rc in sr/                                                                           (outer 36000 s)
#     6 SR report    sr/te_results.py -> sr/TE_RESULTS_<date of the step>.json / .md (rule, choice, sensitivity, curves)    (outer 1800 s)
# rc: 2 usage; 30 + step number on the first failing step (31 smoke, 32 cells, 33 manifest, 34 SR pins, 35 SR run, 36 report).
set -uo pipefail
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
[ $# -eq 2 ] || { echo "usage: chain_te.sh \"Ga Gb Gc Gd\" \"G0 .. G5\""; exit 2; }
run() {  # run <step no> <label> <outer timeout s> <command...>
  local n=$1 lab=$2 t=$3 rc; shift 3
  echo "[chain] step $n $lab start $(date '+%F %T %Z')"
  timeout --kill-after=120 "$t" "$@"; rc=$?
  echo "[chain] step $n $lab rc=$rc $(date '+%F %T %Z')"
  [ $rc -eq 0 ] || { echo "[chain] stopped at step $n ($lab); later steps not started"; exit $((30 + n)); }
}
echo "[chain] TE chain start $(date '+%F %T %Z'); chain sha $(sha256sum "$0" | cut -c1-64)"
run 1 smoke 3600 bash $L/run_te.sh smoke "$1"
run 2 cells 39600 bash $L/run_te.sh cells "$2"
run 3 sr_manifest 1800 $PY -I -B $L/sr/te_sr_manifest.py --out $L/sr/te_sr_manifest.json
run 4 sr_pins 1800 $PY -I -B $L/sr/make_te_sr_pins.py
echo "[chain] step 5 sr_run start $(date '+%F %T %Z') (log sr/run_te_sr.log)"
timeout --kill-after=120 36000 bash $L/sr/run_te_sr.sh > $L/sr/run_te_sr.log 2>&1; rc=$?
echo "$rc" > $L/sr/run_te_sr.rc
echo "[chain] step 5 sr_run rc=$rc $(date '+%F %T %Z')"; tail -15 $L/sr/run_te_sr.log
[ $rc -eq 0 ] || { echo "[chain] stopped at step 5 (sr_run)"; exit 35; }
D=$(date '+%Y%m%d')
run 6 sr_report 1800 $PY -I -B $L/sr/te_results.py --table $L/out/table/TABLE_TE.json --out_json $L/sr/TE_RESULTS_$D.json --out_md $L/sr/TE_RESULTS_$D.md
echo "[chain] TE chain done $(date '+%F %T %Z')"
exit 0
