#!/usr/bin/env bash
# (2026-11-30, item 3) rd_harness on CURRENT (CUR-B runs, bit-identical to the original CURRENT through e044 / e009) x 3 seeds,
# COCO e044 and NUS e009; validation queries + opt_train gallery. One GPU, sequential. Exit = number of failed entries.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; G=${1:?gpu}
mkdir -p $TD/stageRD/out; fail=0
for ds in coco nus; do for s in 42 43 44; do
  case $ds in coco) R=$(ls -d /home/yschoi/GroundedDNA/result/*coco*CURB_N59_s$s*); E=e044;; nus) R=$(ls -d /home/yschoi/GroundedDNA/result/*nuswide*CURB_N59_s$s*); E=e009;; esac
  o=$TD/stageRD/out/${ds}_s$s.npz
  env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=$G GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 timeout 3600 \
    $PY $TD/stageRD/rd_harness.py --ckpt_dir $R/epoch_ckpt/$E --stored $TD/stageSR/out/codes_attempt2_20261125/CURRENT_${ds}_s$s.npz --out $o \
    > $TD/stageRD/out/${ds}_s$s.log 2>&1; rc=$?; echo "$rc|$ds|$s|$(date '+%T')" | tee -a $TD/stageRD/out/entries.txt; [ $rc -eq 0 ] || fail=$((fail+1))
done; done
exit $fail
