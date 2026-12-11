#!/usr/bin/env bash
# VB2D0 D3 runner (PREPARED 2026-11-27; runs once, only after supervision review). A copy of stageSR/diag3/d3/run_d3.sh with only:
# this stage's paths / PIN / manifest; the call goes through vb2d0_d3.py (the pinned d3_shift.run + the VB2D0 arm registration + the VB2
# reproduction gate against the stored accepted D3 result, whose sha is fixed below); timeout 3600 s (more rows than D3). Same env
# (8 threads, CPU, ulimit -v 32 GiB, output cap 50 MiB). Diff: run_vb2d0_d3_vs_run_d3.diff.
# Exit: 0 ok; 3 pins; 7 manifest sha; 4 output exists; 6 ulimit; 1 / 2 wrapper refused or the reproduction gate failed; 11 cap; 12 post pins.
set -u
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/d3
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$D/PINS_VB2D0_D3.txt
MAN=$D/vb2d0_d3_manifest.json
MAN_SHA=b1520174c0872607037e51c0315e5836a11f159dc62046b596acc83a7af22d33
STORED_SHA=d697e5e05fdf140fc5fbd7eedf0c0c2e087f39c598c654a1a30ff2f96768bc16
OUT=$D/out_d3
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=""
cd $D || exit 90
sha256sum -c --quiet $PINS || { echo "[vb2d0-d3] pins broken"; exit 3; }
[ "$(sha256sum $MAN | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[vb2d0-d3] manifest sha differs from the fixed value"; exit 7; }
[ ! -e $OUT ] || { echo "[vb2d0-d3] $OUT exists; it runs once"; exit 4; }
ulimit -v 33554432 || exit 6
T0=$(date +%s); echo "[vb2d0-d3] preflight ok; start $(date '+%F %T %Z')"
timeout --kill-after=60 3600 env -u PYTHONPATH $PY -I $D/vb2d0_d3.py run --manifest $MAN --manifest_sha256 $MAN_SHA \
  --out $OUT --threads 8 --stored_sha256 $STORED_SHA
RC=$?
echo "[vb2d0-d3] rc=$RC $(( $(date +%s) - T0 ))s end $(date '+%F %T %Z')"
sha256sum -c --quiet $PINS; PRC=$?
echo "[vb2d0-d3] post-run pins rc=$PRC"
if [ -e $OUT ]; then
  USED=$(du -sb $OUT | cut -f1); echo "[vb2d0-d3] output bytes $USED"
  [ "$USED" -le 52428800 ] || { echo "[vb2d0-d3] output cap exceeded"; exit 11; }
fi
[ $PRC -eq 0 ] || exit 12
exit $RC
