#!/usr/bin/env bash
# (2026-11-30, item 2b) after the 6 training cells: nesting gate (s42), SR code extraction (BIOG wrapper + sr_codes.py) of
# VB2D0L / FZL x seeds 42 43 44 x {e044 (primary, = the s42 11-27 endpoint), e059 (long endpoint)}, then sr_score VB2D0 vs FZ per
# seed and epoch (baseline FZ). One pass. The nesting gate does NOT stop the run: its verdict is written to out/nest_s42.json, and on a
# failure out/NEST_FAILED is created, so every s42 result is then reported as a separate run, not as a reproduction of the 11-27 / 11-25
# runs (the s43 / s44 comparisons do not depend on it). A failed extraction stops the run (exit 93) and no scoring starts; a failed
# scoring is counted in the exit status. Provenance of e059 and of the extra s42 cells: standing user order 2026-11-28 (longer-length
# endpoint for every training experiment) and the nesting check it requires. Usage: run_s4344_score.sh <gpu>
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageBB/s4344/out; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; S=$TD/stageSR; G=${1:?gpu}; cd $TD || exit 90
mkdir -p $O/codes $O/score
$PY $TD/stageBB/s4344/nest_s42.py $O/nest_s42.json > $O/nest_s42.log 2>&1; nrc=$?; echo "nest rc=$nrc"; [ $nrc -eq 0 ] || { touch $O/NEST_FAILED; echo "NESTING GATE FAILED: s42 results are a separate run, not a reproduction"; }
for arm in VB2D0L FZL; do for s in 42 43 44; do for ep in e044 e059; do
  d=$(ls -d $R/*_td1_coco_V6c1fK64apG0PSLT10W15${arm}_N59_s$s+*) || exit 91
  out=$O/codes/${arm}_s${s}_${ep}.npz; [ -e $out ] && { echo "$out exists"; exit 92; }
  env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=$G GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 timeout 3600 \
    $PY stageRA/postbio_score.py --mode BIOG -- $S/sr_codes.py --result_dir $d/epoch_ckpt/$ep --out $out > ${out%.npz}.log 2>&1
  rc=$?; echo "extract $arm s$s $ep rc=$rc $(date +%T)"; [ $rc -eq 0 ] || exit 93
done; done; done
pids=(); for s in 42 43 44; do for ep in e044 e059; do
  ( timeout --kill-after=60 3600 env -u PYTHONPATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I $S/sr_score.py --dataset coco \
      --codes VB2D0_s$s=$O/codes/VB2D0L_s${s}_$ep.npz --codes FZ_s$s=$O/codes/FZL_s${s}_$ep.npz --baseline FZ_s$s \
      --out $O/score/coco_VB2D0_vs_FZ_s${s}_$ep.json > $O/score/coco_VB2D0_vs_FZ_s${s}_$ep.log 2>&1; r=$?; echo "score s$s $ep rc=$r"; exit $r ) & pids+=($!)
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=$((fail+1)); done
ls $O/score/*.json | wc -l
exit $fail
