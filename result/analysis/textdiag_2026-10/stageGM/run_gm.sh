#!/usr/bin/env bash
# (2026-11-21, stage GM, PREREGISTRATION_GM.md) graded-relevance metrics on the code sets of the 2026-11-09 comparison. CPU only.
#   run_gm.sh selftest            synthetic self-test (no real data, no approval needed)
#   run_gm.sh first DS            one code set (our ON seed 42) of DS in {flickr, nus, coco}  -> out/first_DS.json   (exit 0 only if C1-C3 hold)
#   run_gm.sh all                 the three datasets, in parallel, each once                  -> out/graded_DS.json
# `first` and `all` read official-split files: each checks the approval line in APPROVAL_FILE BEFORE anything official is opened or
# hashed (need -> pins; PINS_GM.txt hashes the three stored comparison outputs). `all` also needs out/first_flickr.json to have passed
# under this pre-registration, scorer and reference. This runner never writes an approval file. Outputs are written once; nothing is
# retried. Exit status = first non-zero child status.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageGM; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha() { sha256sum "$1" | cut -d' ' -f1; }
PRE=$(sha $O/PREREGISTRATION_GM.md)
LINE="approve graded_rescoring prereg=$PRE scorer=$(sha $O/graded_compare.py) runner=$(sha $O/run_gm.sh)"
need() { [ -n "${APPROVAL_FILE:-}" ] && [ -f "$APPROVAL_FILE" ] && grep -qxF "$LINE" "$APPROVAL_FILE" || { echo "refusing $1: no line '$LINE' in APPROVAL_FILE"; exit 3; }; }
pins() { ( cd $O && sha256sum -c --quiet PINS_GM.txt ) || { echo "pins broken (PINS_GM.txt)"; exit 3; }; }
EV="env -u PYTHONPATH OMP_NUM_THREADS=${GM_THREADS:-24} TMPDIR=/data/yschoi/gm_tmp"
MODE=${1:-}; DS=${2:-}
case "$MODE" in
  selftest) mkdir -p /data/yschoi/gm_tmp; cd $O && $EV timeout -k 60 900 $PY graded_compare.py selftest; exit $? ;;
  first)
    [[ "$DS" =~ ^(flickr|nus|coco)$ ]] || { echo "usage: run_gm.sh first flickr|nus|coco"; exit 64; }
    need first; pins; mkdir -p $O/out /data/yschoi/gm_tmp
    cd $O && $EV timeout -k 60 ${GM_FIRST_TIMEOUT:-3600} $PY graded_compare.py --ref $TD/stageT/out/terminal_compare_$DS.json --prereg_sha $PRE --out $O/out/first_$DS.json --only_first
    rc=$?; echo "[gm] $(date '+%F %T') first $DS rc=$rc"; exit $rc ;;
  all)
    need all; pins; mkdir -p $O/out /data/yschoi/gm_tmp
    ( cd $O && $EV $PY graded_compare.py --ref $TD/stageT/out/terminal_compare_flickr.json --prereg_sha $PRE --check_first $O/out/first_flickr.json ) \
      || { echo "refusing all: the first-cell gate (out/first_flickr.json) did not pass"; exit 4; }
    for d in flickr nus coco; do [ -e $O/out/graded_$d.json ] && { echo "refusing: out/graded_$d.json exists (written once)"; exit 1; }; done
    hk=$(df -k --output=avail /home | tail -1); [ "$hk" -ge $((2048 * 1024)) ] || { echo "disk guard: /home below 2048 MiB"; exit 1; }
    echo "[gm] $(date '+%F %T') start: 3 datasets in parallel"; pids=(); frc=0
    for d in flickr nus coco; do
      ( cd $O && $EV timeout -k 60 ${GM_ALL_TIMEOUT:-21600} $PY graded_compare.py --ref $TD/stageT/out/terminal_compare_$d.json --prereg_sha $PRE --out $O/out/graded_$d.json > $O/out/graded_$d.log 2>&1; rc=$?
        echo "[gm] $(date '+%F %T') $d rc=$rc" ; exit $rc ) & pids+=($!)
    done
    for p in "${pids[@]}"; do wait $p || frc=1; done
    echo "[gm] $(date '+%F %T') all done rc=$frc"; exit $frc ;;
  *) echo "usage: run_gm.sh selftest | first DS | all"; exit 64 ;;
esac
