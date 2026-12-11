#!/usr/bin/env bash
# MAQ runner (PREREGISTRATION_MAQ.md). CPU only, no training. Runs once (out/run1 must be absent); no retry; stops at the first failure.
# For ds in flickr, nus, coco: maq_extract.py under the BIOG wrapper (timeout 3600 s) -> maq_score.py (timeout 3600 s, 8 workers).
# rc: 2 usage, 3 pins, 4 output exists, 5 manifest / identity, 10 extraction failed (incl. config.pt binding), 11 scoring failed (gate or error),
#     12 pins changed, 13 a dataset's outputs exceed 2 GiB or are missing (outputs kept), 9 (v2) a preflight refused (no extraction started)
# The 2 GiB cap covers exactly the five per-dataset files named at the cap call; the preflight record / log are NOT counted (they are kept).
set -u
M=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageMAQ
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
OUT=$M/out/run2          # (v2) run1 failed 2026-11-28 21:42 (rc 10, GDNA_NUM_SEMANTIC_PARTS unset) and is kept
[ $# -eq 0 ] || { echo "usage: run_maq.sh (no arguments)"; exit 2; }
[ ! -e $OUT ] || { echo "[maq] $OUT exists; runs once"; exit 4; }
( cd $M && sha256sum -c --quiet PINS_MAQ.txt ) || { echo "[maq] pins broken"; exit 3; }
# (v2) the same environment as stageSR/run_sr_extract.sh / stageSR/tcrtsr/run_tcrtsr.sh extraction steps
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONHASHSEED=0
mkdir -p $OUT || exit 4
echo "[maq] start $(date '+%F %T %Z')"
man() { $PY -I -c "import json,sys; m=json.load(open('$M/maq_manifest.json'))['$1']; print(m['result_dir'], m['sr_codes'], m['sr_score'], m['config_pt'], m['config_pt_sha256'])"; }
# (v2) preflight: build + load + runtime asserts + config binding for ALL three datasets before any extraction (no data read)
for ds in flickr nus coco; do
  read -r RD NPZ SC CFG CFGSHA < <(man $ds) || exit 5
  [ -n "$CFGSHA" ] && [ -f "$RD/model_state_dict.pth" ] || { echo "[maq] $ds manifest entry broken"; exit 5; }
  t0=$(date +%s)
  ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 900 env -u PYTHONPATH -u POSTBIO_DUMP $PY $TD/stageRA/postbio_score.py --mode BIOG -- \
      $M/maq_extract.py --preflight --result_dir "$RD" --sr_codes "$NPZ" --out $OUT/preflight_$ds.json --config_pt "$CFG" --config_sha "$CFGSHA" ) \
      > $OUT/preflight_$ds.log 2>&1
  rc=$?
  # a passing preflight ends with the wrapper's dedicated no-deployment-forward exit 3; maq_preflight_check.py accepts only that, bound to a new
  # identity record (any other rc, line, stale / failing / foreign record refuses)
  $PY -I $M/maq_preflight_check.py --rc $rc --log $OUT/preflight_$ds.log --record $OUT/preflight_$ds.json --manifest $M/maq_manifest.json \
      --dataset $ds --started $t0 >> $OUT/preflight_$ds.log 2>&1 \
    || { echo "[maq] $ds preflight refused (rc=$rc, log $OUT/preflight_$ds.log); no extraction started"; exit 9; }
  echo "[maq] $ds preflight ok"
done
for ds in flickr nus coco; do
  read -r RD NPZ SC CFG CFGSHA < <(man $ds) || exit 5
  [ -n "$CFGSHA" ] || { echo "[maq] $ds manifest has no config.pt binding"; exit 5; }
  [ -n "$RD" ] && [ -f "$RD/model_state_dict.pth" ] || { echo "[maq] $ds manifest entry broken"; exit 5; }
  echo "[maq] $ds extract $(date '+%F %T')"
  ( cd /home/yschoi/gdna_textdiag && timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP $PY $TD/stageRA/postbio_score.py --mode BIOG -- \
      $M/maq_extract.py --result_dir "$RD" --sr_codes "$NPZ" --out $OUT/maq_$ds.npz --config_pt "$CFG" --config_sha "$CFGSHA" ) > $OUT/extract_$ds.log 2>&1 \
    || { echo "[maq] $ds extraction failed (log $OUT/extract_$ds.log)"; exit 10; }
  echo "[maq] $ds score $(date '+%F %T')"
  timeout --kill-after=60 3600 env -u PYTHONPATH $PY -I $M/maq_score.py --dataset $ds --maq $OUT/maq_$ds.npz --sr_codes "$NPZ" --sr_score "$SC" \
      --out $OUT/score_$ds.json --workers 8 > $OUT/score_$ds.log 2>&1 || { echo "[maq] $ds scoring failed (log $OUT/score_$ds.log)"; exit 11; }
  $PY -I $M/maq_output_cap.py --out $OUT/output_cap_$ds.json $OUT/maq_$ds.npz $OUT/maq_$ds.json $OUT/score_$ds.json $OUT/extract_$ds.log \
      $OUT/score_$ds.log || { echo "[maq] $ds output over the 2 GiB cap or missing (kept, not deleted)"; exit 13; }
done
( cd $M && sha256sum -c --quiet PINS_MAQ.txt ) || { echo "[maq] pins changed during the run"; exit 12; }
echo "[maq] ok $(date '+%F %T %Z')"; exit 0
