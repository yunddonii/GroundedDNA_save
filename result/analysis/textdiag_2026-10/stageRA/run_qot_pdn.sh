#!/usr/bin/env bash
# Addendum PDNQ (2026-10-29; copy of run_qot_pdt.sh with the NUS arguments of run_qot_score.sh): the NUS Plan Detach finals (N9 e009, seeds 42-44) scored by the
# unchanged post scorers through cwm_score.py in modes D (positive control), Q10, Q40. ONE process per GPU (step-3b lesson), per-job timeout.
# Outputs stageRA/cwm_<mode>_cocopdt/{mideval,gstrat,slot,decoding}. Ends with "scored N of 9" counts, the patch-fired check and the summary
# (summarize_cwm_pdt.py -> SUMMARY_CWM_PDT.md). Original header of run_qot_score.sh: Stage SOT step 3b, modes Q10 / Q40 on the v6 base finals.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
TD=$PWD; RA=$TD/stageRA; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
C=/home/yschoi/gdna_cache_dense
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
# (PDNQ) wait (bounded, 3 h) until at least 3 GPUs are free, then use at most 3 so the COCO post keeps free GPUs; contiguous chunks (seed-major
# job list) give each GPU one seed's D, Q10 and Q40
t0=$(date +%s); nfree() { local n=0 g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || n=$((n + 1)); done; echo $n; }
until [ "$(nfree)" -ge 3 ]; do [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "3 GPUs not free for 3 h"; exit 1; }; sleep 60; done
mapfile -t GPUS < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#GPUS[@]} -ge 1 ] || { echo "no free GPU"; exit 1; }; echo "free GPUs: ${GPUS[*]} $(date '+%F %T')"
L=$RA/qot_pdn_lists; mkdir -p $L; : > $L/jobs.txt
for s in 42 43 44; do
  m=( $R/*+nuswide_setting1_td1_nus_V6fK64apG0PSPDT_N9_s$s$SUF ); [ ${#m[@]} -eq 1 ] && [ -d "${m[0]}" ] || { echo "expected one run dir for s$s, got ${m[*]}"; exit 1; }
  d=${m[0]}/epoch_ckpt/e009
  [ -s "$d/model_state_dict.pth" ] || { echo "missing $d"; exit 1; }
  for m in D Q10 Q40; do echo "nus $m $d" >> $L/jobs.txt; done
done
echo "jobs: $(wc -l < $L/jobs.txt) (expected 9 run-mode pairs x 4 scorers)"
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
one() {   # $1 ds, $2 mode, $3 epoch dir, $4 gpu
  local ds=$1 m=$2 d=$3 n r=0 REF=$C/nuswide_clip_tokens_s1_v6f CAPF=captions_axes_v6r1.jsonl AXES=v6c FIELD=C_condition
  export CUDA_VISIBLE_DEVICES=$4
  n=$(name "$d"); local O=$RA/cwm_${m}_nuspdt; mkdir -p $O/mideval $O/gstrat $O/slot $O/decoding
  local W="$PY stageRA/cwm_score.py --mode $m --"
  [ -s $O/mideval/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1
  [ -s $O/gstrat/$n.json ] || timeout 7200 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 \
      --caption_file $REF/$CAPF --reference_text_cache $REF --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 3600 nice -n 10 $ENVR $W stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  [ -s $O/decoding/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action \
      --result_dir "$d" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || r=1
  [ $r -eq 0 ] || echo "scoring failed: $ds $m $n"; echo "done $m $n $(date '+%T')"; return $r; }
export -f one name; export RA PY ENVR C
NP=${#GPUS[@]}; [ $NP -gt 3 ] && NP=3; rm -f $L/part_*; split -n l/$NP -d $L/jobs.txt $L/part_
rc=0; pids=(); i=0; for p in $L/part_*; do gpu=${GPUS[$i]}; i=$((i + 1)); ( r=0; while read -r ds m d; do one $ds $m "$d" $gpu || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in mideval gstrat slot decoding; do
  n=$(ls $RA/cwm_{D,Q10,Q40}_nuspdt/$k/*.json 2>/dev/null | wc -l); echo "scored $k: $n of 9"; [ "$n" -eq 9 ] || rc=1
done
nf=$(grep -L "deployment router calls patched [1-9]" $RA/cwm_{Q10,Q40}_nuspdt/*/*.log 2>/dev/null | wc -l); echo "patched-mode logs where the patch did not fire: $nf"; [ "$nf" -eq 0 ] || rc=1
$PY $RA/summarize_cwm_pdn.py > $RA/SUMMARY_CWM_PDN.md 2> $RA/summarize_cwm_pdn.log || rc=1
echo "run_qot_pdn rc=$rc $(date '+%F %T')"; exit "$rc"
