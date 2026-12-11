#!/usr/bin/env bash
# (2026-12-03) arm wiring check, load only (no forward pass): ro_wiring_check.py on the real manifest. CPU.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; R=$TD/stageRO/score; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$TD" || exit 2
echo "START $(date '+%F %T %Z')"
timeout --kill-after=60 3000 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -I "$R/verification/ro_wiring_check.py" \
  "$R/ro_manifest.json" "$R/verification/WIRING_CHECK_20261203.json"
rc=$?; echo "END $(date '+%F %T %Z') rc=$rc"; exit $rc
