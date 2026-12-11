#!/usr/bin/env bash
# D3 runner (PREPARED; runs only after supervision clearance of this exact package). One invocation = the one attempt.
# CPU only, read-only on every input, no forward pass, no training. Stops at the first refusal; no retry, no overwrite,
# no relaxed condition. Limits: 8 CPU threads, ulimit -v 32 GiB, timeout 1800 s (+60 s kill-after), output cap 50 MiB.
# Preflight: PINS_D3.txt (tool, tests, runner, mutation script, manifest builder, manifest, traced shared-tree imports,
# six prefix-cache meta.json files) all match; manifest sha equals the fixed value; output directory absent; no GPU used.
# Post-run: pins re-verified (rc recorded); output size cap.
# Usage: run_d3.sh
set -u
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/d3
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$D/PINS_D3.txt
MAN=$D/d3_manifest.json
MAN_SHA=46abd02ab1d4bd1f1e4641a020651441d9b790b2ef7c2384c8b7137dae350d3f
OUT=$D/out_d3_s42
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd $D || exit 90
sha256sum -c --quiet $PINS || { echo "[d3] pins broken"; exit 3; }
[ "$(sha256sum $MAN | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[d3] manifest sha differs from the fixed value"; exit 7; }
[ ! -e $OUT ] || { echo "[d3] $OUT exists; D3 runs once"; exit 4; }
ulimit -v 33554432 || exit 6
T0=$(date +%s); echo "[d3] preflight ok; start $(date '+%F %T %Z')"
timeout --kill-after=60 1800 env -u PYTHONPATH $PY -I $D/d3_shift.py run --manifest $MAN --manifest_sha256 $MAN_SHA \
  --out $OUT --threads 8
RC=$?
echo "[d3] d3_shift rc=$RC $(( $(date +%s) - T0 ))s end $(date '+%F %T %Z')"
sha256sum -c --quiet $PINS; PRC=$?
echo "[d3] post-run pins rc=$PRC"
if [ -e $OUT ]; then
  USED=$(du -sb $OUT | cut -f1); echo "[d3] output bytes $USED"
  [ "$USED" -le 52428800 ] || { echo "[d3] output cap exceeded"; exit 11; }
fi
[ $PRC -eq 0 ] || exit 12
exit $RC
