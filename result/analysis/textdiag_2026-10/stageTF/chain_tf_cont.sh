#!/usr/bin/env bash
# TF continuation chain (2026-12-11; PREREGISTRATION_TF_AMEND2.md; supervision key TF_preserved_smoke_recheck_and_steps2_6_once_20261211).
# Steps 2-6 of chain_tf.sh, hardcoded, run ONCE after the original chain stopped at step 1 (rc 31, 19:46:13 KST) and after
# smoke_recheck_v2.sh wrote out/smoke_recheck_v2/SMOKE_OK_v2.json. Same commands, outer timeouts and rc codes as chain_tf.sh steps 2-6
# (diff kept in chain_tf_cont_vs_chain_tf.diff); no smoke step, no restart / skip option, no retry. Each step starts only if the previous
# step returned 0; nothing is deleted or overwritten.
#   chain_tf_cont.sh <key> "G0 G1 G2 G3 G4 G5"
# Before any step: <key> must be the exact supervision key; the one-shot marker out/continuation_key_consumed.json is created exclusively
# (an existing marker = the key was already used -> refuse); SMOKE_OK_v2.json must exist; every downstream output must be absent
# (out/cells, out/table, sr/tf_sr_manifest.json, sr/PINS_TFSR.txt / .json, sr/run_tf_sr.log / .rc, sr/out, sr/TF_RESULTS_*, any
# BU0TFS / BU0TFD N59 run dir in the main or worktree result/). run_tf.sh cells re-checks the gate identity itself (rc 8).
#     2 cells   run_tf.sh cells "G0..G5"  18 cells -> check_tf cells -> caps -> PIN verify -> CELLS_OK.json -> table_tf (layer 1) (outer 25200 s)
#     3 SR manifest  sr/tf_sr_manifest.py (54 entries; needs the new checkpoints)                                         (outer 1800 s)
#     4 SR pins      sr/make_tf_sr_pins.py (PINS_TFSR.txt / .json; records manifest_sha256)                               (outer 1800 s)
#     5 SR run       sr/run_tf_sr.sh  BU0 bridge + arm extraction, v2.2 scoring in the sandbox, contract checks, pair recount,
#                    D-a (CPU); log + rc in sr/                                                                           (outer 36000 s)
#     6 SR report    sr/tf_results.py -> sr/TF_RESULTS_<date of the step>.json / .md (rule, choice, sensitivity, curve)     (outer 1800 s)
# rc: 2 usage / wrong key; 29 marker exists or a precondition failed; 30 + step number on the first failing step (32 cells, 33 manifest,
#     34 SR pins, 35 SR run, 36 report).
set -uo pipefail
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
KEY=TF_preserved_smoke_recheck_and_steps2_6_once_20261211
[ $# -eq 2 ] || { echo "usage: chain_tf_cont.sh <key> \"G0 .. G5\""; exit 2; }
[ "$1" = "$KEY" ] || { echo "[cont] wrong key"; exit 2; }
run() {  # run <step no> <label> <outer timeout s> <command...>
  local n=$1 lab=$2 t=$3 rc; shift 3
  echo "[chain] step $n $lab start $(date '+%F %T %Z')"
  timeout --kill-after=120 "$t" "$@"; rc=$?
  echo "[chain] step $n $lab rc=$rc $(date '+%F %T %Z')"
  [ $rc -eq 0 ] || { echo "[chain] stopped at step $n ($lab); later steps not started"; exit $((30 + n)); }
}
echo "[chain] TF continuation (steps 2-6) start $(date '+%F %T %Z'); chain sha $(sha256sum "$0" | cut -c1-64)"
timeout 60 $PY -I - "$L/out/continuation_key_consumed.json" "$KEY" "$(sha256sum "$0" | cut -c1-64)" "$2" <<'KEYEOF' || { echo "[cont] key marker exists or not writable; refused"; exit 29; }
import json, sys, time
p, key, chain, gpus = sys.argv[1:5]
json.dump({"key": key, "consumed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "chain_sha256": chain, "gpus": gpus.split()},
          open(p, "x"), indent=1)
print(f"[cont] key consumed -> {p}")
KEYEOF
[ -f $L/out/smoke_recheck_v2/SMOKE_OK_v2.json ] || { echo "[cont] no SMOKE_OK_v2.json"; exit 29; }
for p in $L/out/cells $L/out/table $L/sr/tf_sr_manifest.json $L/sr/PINS_TFSR.txt $L/sr/PINS_TFSR.json $L/sr/run_tf_sr.log \
         $L/sr/run_tf_sr.rc $L/sr/out; do
  [ ! -e "$p" ] && [ ! -L "$p" ] || { echo "[cont] $p exists; refused"; exit 29; }
done
[ -z "$(ls -d $L/sr/TF_RESULTS_* 2>/dev/null)" ] || { echo "[cont] a TF_RESULTS file exists; refused"; exit 29; }
[ -z "$(ls -d $R/*BU0TF[SD]_N59_s* $WR/*BU0TF[SD]_N59_s* 2>/dev/null)" ] || { echo "[cont] a BU0TFS / BU0TFD N59 run dir exists; refused"; exit 29; }
echo "[cont] preconditions ok $(date '+%F %T %Z')"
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
echo "[chain] TF continuation done $(date '+%F %T %Z')"
exit 0
