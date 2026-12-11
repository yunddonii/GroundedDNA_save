#!/usr/bin/env bash
# SR first scoring (contract v2.1 section 6; 2026-11-25). Unchanged sr_score.py on the attempt-2 validation codes, sequential, CPU 8 threads,
# stop at the first failure, no retry. Per dataset (coco, nus, flickr):
#   <ds>_all_vs_CURRENT_s42      7 codes (CPD_s42, CURRENT_s42-44, OFF_s42-44), paired bootstrap vs CURRENT_s42 (CPD vs CURRENT, same seed)
#   <ds>_CURRENT_vs_OFF_s<seed>  CURRENT_s + OFF_s, paired bootstrap vs OFF_s (seed 42, 43, 44)
# = 12 runs. Preflight: SCORE_PINS_attempt2_20261125.txt (tools, lexicons, every data file the scorer opened in the random-code smoke,
# the 21 code files) all match; the output directory does not exist. Timeouts ~6x the measured random-code 7-model run (score_timing_smoke.py:
# coco 398 s, nus 190 s, flickr 55 s). The CLIP k-means / CLIP cosine references are NOT part of this run.   Usage: run_sr_score.sh
set -u
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR; C=$S/out/codes_attempt2_20261125; OUT=$S/out/score_attempt2_20261125
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd $S || exit 90
sha256sum -c --quiet SCORE_PINS_attempt2_20261125.txt || { echo "[sr-score] pins broken"; exit 3; }
[ ! -e $OUT ] || { echo "[sr-score] $OUT exists; the scoring runs once"; exit 4; }
mkdir -p $OUT || exit 5
echo "[sr-score] preflight ok; start $(date '+%F %T %Z')"
run() { local name=$1 tmo=$2 t0 rc; shift 2; t0=$(date +%s); echo "[sr-score] $name start $(date '+%T') timeout ${tmo}s"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH $PY -I $S/sr_score.py "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1; rc=$?
  echo "[sr-score] $name rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -eq 0 ] || { echo "[sr-score] stopped at $name (rc $rc); later runs not started"; exit 10; }; }
n=0
for ds in coco nus flickr; do
  case $ds in coco) T=2400;; nus) T=1200;; flickr) T=600;; esac
  a=(); for m in CPD_s42 CURRENT_s42 CURRENT_s43 CURRENT_s44 OFF_s42 OFF_s43 OFF_s44; do a+=(--codes "$m=$C/${m%_s*}_${ds}_s${m##*_s}.npz"); done
  run ${ds}_all_vs_CURRENT_s42 $T --dataset $ds "${a[@]}" --baseline CURRENT_s42; n=$((n + 1))
  for s in 42 43 44; do
    run ${ds}_CURRENT_vs_OFF_s$s $T --dataset $ds --codes "CURRENT_s$s=$C/CURRENT_${ds}_s$s.npz" --codes "OFF_s$s=$C/OFF_${ds}_s$s.npz" --baseline OFF_s$s
    n=$((n + 1))
  done
done
echo "[sr-score] all $n runs done; end $(date '+%F %T %Z')"; exit 0
