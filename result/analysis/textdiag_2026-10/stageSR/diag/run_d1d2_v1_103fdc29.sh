#!/usr/bin/env bash
# D-1 / D-2 runner (PREPARED, NOT RUN; needs a supervision clearance). One step: diag_d1d2.py on the existing CURRENT s42
# COCO code file (read-only; no model). Limits: CPU threads 8, ulimit -v 32 GiB, timeout 1800 s (+60 kill), output cap 20 MiB.
# Preflight: PINS_D1D2.txt (tool, tests, runner, both COCO 2014 instance files) and the SR scoring pins
# (SR tools, lexicons, data files, the 21 code files incl. CURRENT_coco_s42.npz). The output directory must not exist.
# Stop on failure; no retry, no overwrite.   Usage: run_d1d2.sh
set -u
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag
S=$(dirname $D)
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
OUT=$D/out_d1d2_s42
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd $D || exit 90
sha256sum -c --quiet PINS_D1D2.txt || { echo "[d1d2] pins broken"; exit 3; }
( cd $S && sha256sum -c --quiet SCORE_PINS_attempt2_20261125.txt ) || { echo "[d1d2] SR scoring pins broken"; exit 3; }
[ ! -e $OUT ] || { echo "[d1d2] $OUT exists; runs once"; exit 4; }
mkdir -p $OUT || exit 5
ulimit -v 33554432 || exit 6
t0=$(date +%s); echo "[d1d2] start $(date '+%F %T %Z')"
timeout --kill-after=60 1800 env -u PYTHONPATH $PY -I $D/diag_d1d2.py --codes CURRENT_s42=$S/out/codes_attempt2_20261125/CURRENT_coco_s42.npz \
  --out $OUT/D1D2_CURRENT_s42.json > $OUT/d1d2.log 2>&1; rc=$?
echo "[d1d2] rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -eq 0 ] || { echo "[d1d2] failed (rc $rc)"; exit 10; }
used=$(du -sb $OUT | cut -f1); [ "$used" -le 20971520 ] || { echo "[d1d2] output cap exceeded ($used)"; exit 11; }
echo "[d1d2] done $(date '+%F %T %Z')"; exit 0
