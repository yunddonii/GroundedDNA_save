#!/usr/bin/env bash
# SRB-s42 runner v2 (PREPARED, NOT RUN; each stage needs its own supervision clearance).
# Stages (separate invocations; each refuses to start if its output directory exists; stop at the first failure; no retry,
# no overwrite, no relaxed condition):
#   anchor    OH epoch 199 pilot extraction on the substitute features (observes the feature sha256) + 3-way anchor
#   regress   CURRENT s42 re-score regression against the fixed, hash-identified reference pair (no model extraction)
#   extract14 the other 14 roster rows; needs anchor + regress completion records; every row must use the pilot's features
#   score     srb_score: CURRENT s42 vs the 15 roster rows; needs anchor + regress + extract14 completion records
# Completion (22:51 §5): a stage writes COMPLETE.json (srb_stage.py record) only after all its steps and output caps
# passed; the next stage checks those records (current pins sha, output hashes, exact roster) BEFORE its directory exists.
# This is a technical completion check, not a scientific gate.
# Every python call: env -u PYTHONPATH -u SR_SRC, python -I. Limits per step: CPU threads 8, ulimit -v 32 GiB, timeout
#   --kill-after 60 (extract step 600 s, anchor compare 300 s, regress 900 s, score 3600 s, record/check 120 s), output cap
#   per stage (extract14 200 MiB, anchor / regress 20 MiB, score 500 MiB).
# Preflight every stage: PINS_SRB_s42_v2.txt (SRB tools + tests + this runner + manifest v2 + reference pair + code +
#   provenance + OH old files + baseline/*.py + the SR import closure) all match.
# Usage: run_srb.sh anchor|regress|extract14|score
set -u
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
S=$(dirname $B)
MAN=$B/manifest/SRB_MANIFEST_s42_v2.json
PINS=$B/PINS_SRB_s42_v2.txt
OUT=$B/out_s42
ROSTER14="cibhash_estar cibhash_final cimon_estar cimon_final mls3rduh_estar greedyhash_estar bihalf_estar bihalf_final oh_estar sdc_paper_estar sdc_paper_final hhch_estar hhch_final crovca_estar"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
STAGE=${1:-}
case "$STAGE" in anchor|regress|extract14|score) ;; *) echo "usage: run_srb.sh anchor|regress|extract14|score"; exit 2;; esac
cd $B || exit 90
sha256sum -c --quiet $PINS || { echo "[srb] SRB pins broken"; exit 3; }
pyrun() { timeout --kill-after=60 "$1" env -u PYTHONPATH -u SR_SRC $PY -I "${@:2}"; }
# prerequisites are checked BEFORE the stage directory exists (a refusal leaves nothing behind)
FEAT=""
if [ "$STAGE" = extract14 ]; then
  FEAT=$(pyrun 120 $B/srb_stage.py check --need anchor,regress --out-root $OUT --pins $PINS --print features) \
    || { echo "[srb] extract14 needs valid anchor + regress completion records"; exit 13; }
fi
if [ "$STAGE" = score ]; then
  pyrun 120 $B/srb_stage.py check --need anchor,regress,extract14 --out-root $OUT --pins $PINS > /dev/null \
    || { echo "[srb] score needs valid anchor + regress + extract14 completion records"; exit 13; }
fi
D=$OUT/$STAGE
[ ! -e $D ] || { echo "[srb] $D exists; each stage runs once"; exit 4; }
mkdir -p $D || exit 5
ulimit -v 33554432 || exit 6
echo "[srb] $STAGE preflight ok; start $(date '+%F %T %Z')"
cap() { local lim=$1 used; used=$(du -sb $D | cut -f1); [ "$used" -le "$lim" ] || { echo "[srb] output cap exceeded ($used > $lim bytes)"; exit 11; }; }
step() { local name=$1 tmo=$2 t0 rc; shift 2; t0=$(date +%s); echo "[srb] $name start $(date '+%T') timeout ${tmo}s"
  pyrun "$tmo" "$@" > $D/$name.log 2>&1; rc=$?
  echo "[srb] $name rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -eq 0 ] || { echo "[srb] stopped at $name (rc $rc); later steps not started"; exit 10; }; }
complete() { pyrun 120 $B/srb_stage.py record --stage $STAGE --dir $D --pins $PINS "$@" > $D/record.log 2>&1 \
  || { echo "[srb] completion record refused (see $D/record.log); no COMPLETE.json written"; exit 14; }; }
case $STAGE in
  anchor)
    step extract_oh_final 600 $B/srb_extract.py --manifest $MAN --method oh --role final --out $D/oh_final.npz --threads 8
    cap 20971520
    step anchor_compare 300 $B/srb_anchor.py --new $D/oh_final.npz --new_sidecar $D/oh_final.json --out $D/anchor_oh_e199.json
    cap 20971520
    complete ;;
  regress)
    step regress_current_s42 900 $B/srb_regress.py --out $D/regress_current_s42.json
    cap 20971520
    complete ;;
  extract14)
    n=0
    for name in $ROSTER14; do
      m=${name%_*}; r=${name##*_}
      step extract_$name 600 $B/srb_extract.py --manifest $MAN --method $m --role $r --out $D/$name.npz --threads 8 --expect_features_sha $FEAT
      cap 209715200; n=$((n + 1))
    done
    [ $n -eq 14 ] || { echo "[srb] expected 14 extractions, ran $n"; exit 12; }
    complete --features_sha $FEAT ;;
  score)
    args=(--current CURRENT_s42=$S/out/codes_attempt2_20261125/CURRENT_coco_s42.npz --baseline oh_final=$OUT/anchor/oh_final.npz)
    for name in $ROSTER14; do args+=(--baseline "$name=$OUT/extract14/$name.npz"); done
    step score_srb_s42 3600 $B/srb_score.py "${args[@]}" --out $D/SRB_s42.json
    cap 524288000 ;;
esac
echo "[srb] $STAGE done; end $(date '+%F %T %Z')"; exit 0
