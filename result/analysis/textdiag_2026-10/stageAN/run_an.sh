#!/usr/bin/env bash
# (2026-12-01, user question 2) an_dump on CURRENT (CUR-B, bit-identical through COCO e044 / NUS e009) seed 42 (+43/44 if asked).
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; G=${1:?gpu}; shift
fail=0
for spec in "$@"; do ds=${spec%_*}; s=${spec#*_}
  case $ds in coco) R=$(ls -d /home/yschoi/GroundedDNA/result/*coco*CURB_N59_s$s*); E=e044;; nus) R=$(ls -d /home/yschoi/GroundedDNA/result/*nuswide*CURB_N59_s$s*); E=e009;; esac
  env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=$G GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 timeout 3600 \
    $PY $TD/stageAN/an_dump.py --ckpt_dir $R/epoch_ckpt/$E --out $TD/stageAN/out/${ds}_s$s.npz > $TD/stageAN/out/${ds}_s$s.log 2>&1
  rc=$?; echo "$rc|$ds|$s|$(date '+%T')" | tee -a $TD/stageAN/out/entries.txt; [ $rc -eq 0 ] || fail=$((fail+1))
done
exit $fail
