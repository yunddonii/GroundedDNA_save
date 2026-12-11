#!/usr/bin/env bash
# SRB-s42 runner (PREPARED, NOT RUN; each stage needs its own supervision clearance).
# Stages (separate invocations; each refuses to start if its output directory exists; stop at the first failure; no retry,
# no overwrite, no relaxed condition):
#   anchor    OH epoch 199 extraction on the substitute features + same-feature anchor comparison (srb_anchor)
#   regress   CURRENT s42 real-code re-score regression against the existing SR score (no model extraction)
#   extract14 the remaining 14 manifest-listed checkpoints (all except OH final), sequential
#   score     srb_score: CURRENT s42 vs the 15 baseline rows (needs anchor + extract14 complete)
# Limits per step: CPU threads 8 (OMP/MKL/torch), address space ulimit -v 32 GiB, timeout --kill-after 60
#   (extract step 600 s, anchor compare 300 s, regress 900 s, score 3600 s), output cap per stage (extract 200 MiB total,
#   regress / anchor 20 MiB, score 500 MiB) checked after every step.
# Preflight every stage: PINS_SRB_s42.txt (SRB tools, this runner, manifest, provenance, OH old files, baseline/*.py source)
#   and the SR scoring pins SCORE_PINS_attempt2_20261125.txt (SR tools, lexicons, data files, the 21 code files) all match.
# Usage: run_srb.sh anchor|regress|extract14|score
set -u
B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline
S=$(dirname $B)
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
MAN=$B/manifest/SRB_MANIFEST_s42.json
OUT=$B/out_s42
REF=$S/out/score_attempt2_20261125
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
STAGE=${1:-}
case "$STAGE" in anchor|regress|extract14|score) ;; *) echo "usage: run_srb.sh anchor|regress|extract14|score"; exit 2;; esac
cd $B || exit 90
sha256sum -c --quiet PINS_SRB_s42.txt || { echo "[srb] SRB pins broken"; exit 3; }
( cd $S && sha256sum -c --quiet SCORE_PINS_attempt2_20261125.txt ) || { echo "[srb] SR scoring pins broken"; exit 3; }
if [ "$STAGE" = score ]; then   # inputs checked BEFORE the stage directory exists (a refusal leaves nothing behind)
  [ -f $OUT/anchor/oh_final.npz ] && [ $(ls $OUT/extract14/*.npz 2>/dev/null | wc -l) -eq 14 ] || { echo "[srb] anchor / extract14 outputs incomplete"; exit 13; }
fi
D=$OUT/$STAGE
[ ! -e $D ] || { echo "[srb] $D exists; each stage runs once"; exit 4; }
mkdir -p $D || exit 5
ulimit -v 33554432 || exit 6
echo "[srb] $STAGE preflight ok; start $(date '+%F %T %Z')"
cap() { local lim=$1 used; used=$(du -sb $D | cut -f1); [ "$used" -le "$lim" ] || { echo "[srb] output cap exceeded ($used > $lim bytes)"; exit 11; }; }
step() { local name=$1 tmo=$2 t0 rc; shift 2; t0=$(date +%s); echo "[srb] $name start $(date '+%T') timeout ${tmo}s"
  timeout --kill-after=60 "$tmo" env -u PYTHONPATH $PY -I "$@" > $D/$name.log 2>&1; rc=$?
  echo "[srb] $name rc=$rc $(( $(date +%s) - t0 ))s"; [ $rc -eq 0 ] || { echo "[srb] stopped at $name (rc $rc); later steps not started"; exit 10; }; }
case $STAGE in
  anchor)
    step extract_oh_final 600 $B/srb_extract.py --manifest $MAN --method oh --role final --out $D/oh_final.npz --threads 8
    cap 20971520
    step anchor_compare 300 $B/srb_anchor.py --new $D/oh_final.npz --new_sidecar $D/oh_final.json --out $D/anchor_oh_e199.json
    cap 20971520 ;;
  regress)
    step regress_current_s42 900 $B/srb_regress.py --codes CURRENT_s42=$S/out/codes_attempt2_20261125/CURRENT_coco_s42.npz \
      --ref_json $REF/coco_all_vs_CURRENT_s42.json --ref_perquery $REF/coco_all_vs_CURRENT_s42_perquery.npz --out $D/regress_current_s42.json
    cap 20971520 ;;
  extract14)
    n=0
    for mr in cibhash:estar cibhash:final cimon:estar cimon:final mls3rduh:estar greedyhash:estar bihalf:estar bihalf:final \
              oh:estar sdc_paper:estar sdc_paper:final hhch:estar hhch:final crovca:estar; do
      m=${mr%%:*}; r=${mr##*:}
      step extract_${m}_${r} 600 $B/srb_extract.py --manifest $MAN --method $m --role $r --out $D/${m}_${r}.npz --threads 8
      cap 209715200; n=$((n + 1))
    done
    [ $n -eq 14 ] || { echo "[srb] expected 14 extractions, ran $n"; exit 12; } ;;
  score)
    A=$OUT/anchor; X=$OUT/extract14
    args=(--current CURRENT_s42=$S/out/codes_attempt2_20261125/CURRENT_coco_s42.npz --baseline oh_final=$A/oh_final.npz)
    for f in $X/*.npz; do args+=(--baseline "$(basename ${f%.npz})=$f"); done
    step score_srb_s42 3600 $B/srb_score.py "${args[@]}" --out $D/SRB_s42.json
    cap 524288000 ;;
esac
echo "[srb] $STAGE done; end $(date '+%F %T %Z')"; exit 0
