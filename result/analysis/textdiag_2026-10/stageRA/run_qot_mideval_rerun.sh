#!/usr/bin/env bash
# Stage SOT step 3b rerun (2026-10-29): only the 12 offline_mideval jobs of run_qot_score.sh that hit the 3600 s timeout. Cause: 2 processes
# per GPU; the QOT solve launches many small kernels and time-slicing made it ~13x slower (130 s/batch vs 10 s/batch). Here: ONE process
# per GPU, timeout 7200 s. Same scorer call, same output paths; the failed round-1 logs are kept in qot_lists/round1_timeout_logs/.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
TD=$PWD; RA=$TD/stageRA; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
mapfile -t GPUS < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#GPUS[@]} -ge 1 ] || { echo "no free GPU"; exit 1; }; echo "free GPUs: ${GPUS[*]} $(date '+%F %T')"
L=$RA/qot_lists; : > $L/rerun_jobs.txt
while read -r ds m d; do
  n="$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"
  [ -s $RA/cwm_${m}_$ds/mideval/$n.json ] || echo "$ds $m $d $n" >> $L/rerun_jobs.txt
done < $L/jobs.txt
echo "rerun jobs: $(wc -l < $L/rerun_jobs.txt) (expected 12)"
one() {   # $1 ds, $2 mode, $3 epoch dir, $4 name, $5 gpu
  local ds=$1 m=$2 d=$3 n=$4 O=$RA/cwm_${2}_$1/mideval; export CUDA_VISIBLE_DEVICES=$5
  timeout 7200 nice -n 10 $ENVR $PY stageRA/cwm_score.py --mode $m -- stagePD/offline_mideval.py --result_dir "$d" --out $O/$n.json > $O/$n.log 2>&1 \
    || { echo "mideval failed: $ds $m $n rc=$?"; return 1; }; echo "done $ds $m $n $(date '+%T')"; }
export -f one; export RA PY ENVR
rm -f $L/rpart_*; split -n r/${#GPUS[@]} -d $L/rerun_jobs.txt $L/rpart_
rc=0; pids=(); i=0; for p in $L/rpart_*; do gpu=${GPUS[$i]}; i=$((i + 1)); ( r=0; while read -r ds m d n; do one $ds $m "$d" $n $gpu || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in mideval gstrat slot decoding; do
  n=$(ls $RA/cwm_{Q10,Q40}_{coco,nus,flickr25k}/$k/*.json 2>/dev/null | wc -l); echo "scored $k: $n of 18"; [ "$n" -eq 18 ] || rc=1
done
nf=$(grep -L "deployment router calls patched [1-9]" $RA/cwm_{Q10,Q40}_*/*/*.log 2>/dev/null | wc -l); echo "patched-mode logs where the patch did not fire: $nf"; [ "$nf" -eq 0 ] || rc=1
$PY $RA/summarize_cwm_score.py > $RA/SUMMARY_CWM_SCORE_Q.md 2> $RA/summarize_cwm_score_q.log || rc=1
echo "run_qot_mideval_rerun rc=$rc $(date '+%F %T')"; exit "$rc"
