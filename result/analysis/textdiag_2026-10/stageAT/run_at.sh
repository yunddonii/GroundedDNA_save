#!/usr/bin/env bash
# (2026-12-02, user order) T1/T2 diagnostics: at_t1t2.py on fixed checkpoints. Entries: <base>_<ds>_s<seed>, base in cur|cpd.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; G=${1:?gpu}; shift
RES=/home/yschoi/GroundedDNA/result; fail=0
for spec in "$@"; do base=${spec%%_*}; rest=${spec#*_}; ds=${rest%_*}; s=${rest#*_s}
  case $base in cur) TAG=CURB_N59;; cpd) TAG=CPDXB_N59;; *) echo "bad base $base"; exit 2;; esac
  case $ds in coco) R=$(ls -d $RES/*mscoco*${TAG}_s$s+*); E=e044;; nus) R=$(ls -d $RES/*nuswide*${TAG}_s$s+*); E=e009;;
              flickr) R=$(ls -d $RES/*flickr25k*${TAG}_s$s+*); E=e009;; *) echo "bad ds $ds"; exit 2;; esac
  [ "$(echo "$R" | wc -l)" = 1 ] && [ -d "$R/epoch_ckpt/$E" ] || { echo "run dir not unique or missing: $spec"; exit 2; }
  env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=$G GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 timeout -k 60 1800 \
    $PY $TD/stageAT/at_t1t2.py --ckpt_dir $R/epoch_ckpt/$E --out $TD/stageAT/out/$spec.npz > $TD/stageAT/out/$spec.log 2>&1
  rc=$?; echo "$rc|$spec|$(date '+%T')" | tee -a $TD/stageAT/out/entries.txt; [ $rc -eq 0 ] || fail=$((fail+1))
done
exit $fail
