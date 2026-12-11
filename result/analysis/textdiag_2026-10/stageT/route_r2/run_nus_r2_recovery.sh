#!/usr/bin/env bash
# NUS R2 recovery: PREPARED, NOT RUN, not active without its own approval line (RECOVERY_NUS_R2_20261109.md).
# One attempt of the fixed NUSWIDE terminal_compare argv from official_evaluation_ready_inputs_20261106.json, unchanged
# (argv, env -u PYTHONPATH, cwd /home/yschoi/gdna_textdiag, inputs, output path), under a finite outer bound only.
# Touches nothing of Flickr R2 or COCO; does not call run_terminal_parallel_r3.sh or run_terminal_coco_r2.sh except their read-only pins.
# Refuses if: no approval line; a pin is broken; the argv is not the fixed NUS argv; the NUS output exists (complete or partial: reviewed
# first, never deleted or overwritten); any NUS terminal_compare / timeout process is alive; this recovery was already attempted
# (marker, log or status present); the original attempt's log is missing; /home below 4100 MiB.
# Records the child's exact exit status in its own status file and exits with it.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd /home/yschoi/gdna_textdiag || exit 90
ST=$TD/stageT; R2D=$ST/route_r2; R2RUN=$R2D/run_terminal_coco_r2.sh; PINS3=$R2D/TERMINAL_PINS_r3.txt
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SUP=/home/yschoi/GroundedDNA/docs/research_supervision_20261031
PLAN=$SUP/terminal_evaluation_plan_20261102.txt; INPUTS=$SUP/official_evaluation_ready_inputs_20261106.json
DOC=$R2D/RECOVERY_NUS_R2_20261109.md; RPINS=$R2D/RECOVERY_PINS_nus_r2.txt
OUTX=$ST/out/terminal_compare_nus.json                          # the output path inside the fixed argv
LOGD=$ST/r3_logs; OLOG=$LOGD/r2_NUSWIDE.log                      # the original attempt's log: kept, never written here
RLOG=$LOGD/r2_NUSWIDE_recovery.log; RSTAT=$LOGD/r2_NUSWIDE_recovery.status; MARK=$LOGD/r2_NUSWIDE_recovery.attempt
NUSPAT='[t]erminal_compare.py.*--dataset NUSWIDE'                # matches the python child and its timeout parent
KA=120; TO=28800                                                 # kill-after grace (s); outer bound (s), basis in the recovery doc
x() { "$@"; }                                                    # the child goes through x; gate tests run a copy in which x only records
sha() { sha256sum "$1" | cut -d' ' -f1; }
need() { [ -n "${APPROVAL_FILE:-}" ] && [ -f "$APPROVAL_FILE" ] && grep -qxF "$1" "$APPROVAL_FILE" || { echo "refusing: no line '$1' in APPROVAL_FILE"; exit 3; }; }
L_REC="approve nus_r2_recovery plan=$(sha $PLAN) inputs=$(sha $INPUTS) recovery=$(sha $DOC)"
pins() { bash $R2RUN pins || exit 1; sha256sum -c --quiet $PINS3 || { echo "r3 pin broken"; exit 1; }
  sha256sum -c --quiet $RPINS || { echo "recovery pin broken"; exit 1; }; echo "pins hold: r2 set + r3 + recovery"; }
nusargv() { mapfile -d '' -t AN < <(env -u PYTHONPATH $PY -c 'import json,sys; [print(a, end="\0") for r in json.load(open(sys.argv[1]))["R2"] if r["dataset"] == "NUSWIDE" for a in r["command_argv"]]' $INPUTS)
  [ ${#AN[@]} -gt 10 ] || { echo "refusing: NUS argv not found in $INPUTS"; exit 1; }
  [ "${AN[-2]}" = --out ] && [ "${AN[-1]}" = "$OUTX" ] || { echo "refusing: NUS argv does not end with --out $OUTX"; exit 1; }
  printf '%s\n' "${AN[@]}" | grep -qx NUSWIDE || { echo "refusing: argv has no NUSWIDE dataset"; exit 1; }; }
preflight() {
  pins; nusargv
  { [ -e "$OUTX" ] || [ -L "$OUTX" ]; } && { echo "refusing: $OUTX exists; review it (complete or partial) first; nothing is deleted or overwritten"; exit 1; }
  pgrep -af "$NUSPAT" > /dev/null && { echo "refusing: a NUS terminal_compare or timeout process is still alive:"; pgrep -af "$NUSPAT" | cut -c1-160; exit 1; }
  for f in $MARK $RLOG $RSTAT; do [ -e $f ] && { echo "refusing: $f exists; one recovery attempt only"; exit 1; }; done
  [ -e $OLOG ] || { echo "refusing: the original attempt's log $OLOG is missing"; exit 1; }
  hk=$(df -k --output=avail /home | tail -1); [ "$hk" -ge $((4100 * 1024)) ] || { echo "disk guard: /home below the 4100 MiB reserve"; exit 1; }; }
case ${1:-} in
plan) echo "needs line:"; echo "  $L_REC"; echo "bound: timeout -k $KA $TO"; echo "output: $OUTX"; echo "log/status/marker: $RLOG $RSTAT $MARK";;
check) preflight; echo "preflight passes (nothing run)";;
run)
  need "$L_REC"; preflight
  # the marker is the one-attempt lock: created exclusively (noclobber = O_EXCL); if it exists or the write fails, no child starts
  ( set -C; printf 'attempt started %s; pid %s; argv sha256 %s\n' "$(date '+%F %T %Z')" $$ "$(printf '%s\0' "${AN[@]}" | sha256sum | cut -c1-64)" > "$MARK" ) 2>/dev/null \
    || { echo "refusing: could not create $MARK exclusively (another attempt holds it, or the write failed); child not started"; exit 1; }
  echo "[nus-recovery] $(date '+%F %T') start: timeout -k $KA $TO <fixed NUS argv>, log $RLOG"; t0=$(date +%s); s0=$(date '+%F %T')
  x timeout -k $KA $TO "${AN[@]}" > $RLOG 2>&1; rc=$?
  t1=$(date +%s); printf 'rc=%s start=%s end=%s seconds=%s\n' $rc "$s0" "$(date '+%F %T')" $((t1 - t0)) > $RSTAT
  echo "[nus-recovery] $(date '+%F %T') child rc $rc after $((t1 - t0)) s; output $( [ -s $OUTX ] && echo present || echo absent )"; exit $rc;;
*) echo "usage: run_nus_r2_recovery.sh plan|check|run"; exit 2;;
esac
