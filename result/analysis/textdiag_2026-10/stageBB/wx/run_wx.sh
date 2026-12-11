#!/usr/bin/env bash
# (v3 2026-11-27: only MAN_SHA changed, manifest v3 with the train lists; v2 in v2_preserved/)
# WX runner (2026-11-27; whitening diagnostic of the existing VTB2 checkpoints; no training). One invocation = the one attempt. CPU only.
#   preflight: PINS_WX.txt all match; manifest sha = the fixed value; out/ absent; wx_diag.py static over ALL six entries (byte identities)
#   CTRL_coco, CTRL_nus, CTRL_flickr (frozen text suffix) -> wx_diag.py ctrl_gate (fixed) -> VTB2_coco, VTB2_nus, VTB2_flickr
#   post-run pins. Stops at the first failure; no retry, no overwrite.
# Exit: 0 ok; 2 preflight; 3 pins; 4 output exists; 5 static identity; 10 an entry failed; 11 ctrl gate failed; 12 post-run pins.
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/wx
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
MAN=$T/wx_manifest.json
MAN_SHA=532b064850039c1f5f11bc2f8844a5c5e9c07f08ae2a2a6a129d80b2e6277ef2
OUT=$T/out
ENVX="env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8"
cd $T || exit 2
sha256sum -c --quiet PINS_WX.txt || { echo "[wx] pins broken"; exit 3; }
[ "$(sha256sum $MAN | cut -d' ' -f1)" = "$MAN_SHA" ] || { echo "[wx] manifest sha differs"; exit 2; }
[ ! -e $OUT ] || { echo "[wx] $OUT exists; WX runs once"; exit 4; }
$ENVX $PY -I $T/wx_diag.py static --manifest $MAN --manifest_sha $MAN_SHA || { echo "[wx] static identity refused; nothing run"; exit 5; }
mkdir -p $OUT || exit 2
echo "[wx] preflight ok; start $(date '+%F %T %Z')"
for e in CTRL_coco CTRL_nus CTRL_flickr; do
  echo "[wx] $e start $(date '+%T')"
  timeout --kill-after=60 3600 $ENVX nice -n 10 $PY -I $T/wx_diag.py real --manifest $MAN --manifest_sha $MAN_SHA --entry $e > $OUT/$e.log 2>&1 \
    || { echo "[wx] $e failed (log $OUT/$e.log)"; exit 10; }
  echo "[wx] $e done $(date '+%T')"
done
$PY -I $T/wx_diag.py ctrl_gate $OUT/WX_CTRL_coco.json $OUT/WX_CTRL_nus.json $OUT/WX_CTRL_flickr.json > $OUT/ctrl_gate.log 2>&1 \
  || { echo "[wx] ctrl gate FAILED (see $OUT/ctrl_gate.log); VTB2 entries not run"; exit 11; }
echo "[wx] ctrl gate pass"
for e in VTB2_coco VTB2_nus VTB2_flickr; do
  echo "[wx] $e start $(date '+%T')"
  timeout --kill-after=60 3600 $ENVX nice -n 10 $PY -I $T/wx_diag.py real --manifest $MAN --manifest_sha $MAN_SHA --entry $e > $OUT/$e.log 2>&1 \
    || { echo "[wx] $e failed (log $OUT/$e.log)"; exit 10; }
  echo "[wx] $e done $(date '+%T')"
done
sha256sum -c --quiet PINS_WX.txt || { echo "[wx] pins changed during the run"; exit 12; }
echo "[wx] all done $(date '+%F %T %Z')"; exit 0
