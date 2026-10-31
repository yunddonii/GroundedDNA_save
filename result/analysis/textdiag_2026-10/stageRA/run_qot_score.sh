#!/usr/bin/env bash
# Stage SOT step 3b (2026-10-29; copy of run_cwm_score.sh): deployment-only sparse OT (modes Q10 / Q40) scored like the 1-3 follow-up, on GPUs
# (the QOT solve is slow on CPU). Original header of run_cwm_score.sh:
# 1-3 follow-up batch (plan v3 §00.4-2, 2026-10-28): the unchanged post scorers (offline_mideval, global_stratified, slot_structure,
# codon_word_decoding) on the v6 base finals (COCO N44 e044, NUS / Flickr N9 e009; seeds 42-44) under cwm_score.py modes D / MX / AM.
# CPU (as the posts), 12 parallel parts, per-job timeout. Starts after the SN/TC post finished (bounded wait) so it does not slow the cells
# or their scoring. Ends with "scored N of N" counts and the D control (D must equal the existing base scores and the logged eval mAP@R).
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
TD=$PWD; RA=$TD/stageRA; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
RUNS=/data/yschoi/gdna_p3exec_authority/runs; C=/home/yschoi/gdna_cache_dense
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
t0=$(date +%s)
mapfile -t GPUS < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#GPUS[@]} -ge 1 ] || { echo "no free GPU"; exit 1; }; echo "free GPUs: ${GPUS[*]} $(date '+%F %T')"
L=$RA/qot_lists; mkdir -p $L; : > $L/jobs.txt
for s in 42 43 44; do
  for spec in "coco|$R/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s$s$SUF/epoch_ckpt/e044" \
              "nus|$R/261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s$s$SUF/epoch_ckpt/e009" \
              "flickr25k|$R/261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s$s$SUF/epoch_ckpt/e009"; do
    ds=${spec%%|*}; d=${spec#*|}; [ -s "$d/model_state_dict.pth" ] || { echo "missing $d"; exit 1; }
    for m in Q10 Q40; do echo "$ds $m $d" >> $L/jobs.txt; done
  done
done
echo "jobs: $(wc -l < $L/jobs.txt) (expected 18 run-mode pairs x 4 scorers)"
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
one() {   # $1 ds, $2 mode, $3 epoch dir, $4 gpu
  local ds=$1 m=$2 d=$3 n r=0 REF CAPF AXES FIELD EXTRA=""; export CUDA_VISIBLE_DEVICES=$4
  case $ds in
    coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";;
  esac
  n=$(name "$d"); local O=$RA/cwm_${m}_$ds; mkdir -p $O/mideval $O/gstrat $O/slot $O/decoding
  local W="$PY stageRA/cwm_score.py --mode $m --"
  [ -s $O/mideval/$n.json ] || timeout 3600 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1
  [ -s $O/gstrat/$n.json ] || timeout 3600 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 \
      --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 2400 nice -n 10 $ENVR $W stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  [ -s $O/decoding/$n.json ] || timeout 3600 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action \
      --result_dir "$d" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || r=1
  [ $r -eq 0 ] || echo "scoring failed: $ds $m $n"; return $r; }
export -f one name; export RA PY ENVR C
NP=$(( ${#GPUS[@]} * 2 )); rm -f $L/part_*; split -n r/$NP -d $L/jobs.txt $L/part_
rc=0; pids=(); i=0; for p in $L/part_*; do gpu=${GPUS[$(( i % ${#GPUS[@]} ))]}; i=$((i + 1)); ( r=0; while read -r ds m d; do one $ds $m "$d" $gpu || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in mideval gstrat slot decoding; do
  n=$(ls $RA/cwm_{Q10,Q40}_{coco,nus,flickr25k}/$k/*.json 2>/dev/null | wc -l); echo "scored $k: $n of 18"; [ "$n" -eq 18 ] || rc=1
done
# patched modes must have fired on every scorer log; D must never patch
nf=$(grep -L "deployment router calls patched [1-9]" $RA/cwm_{Q10,Q40}_*/*/*.log 2>/dev/null | wc -l); echo "patched-mode logs where the patch did not fire: $nf"; [ "$nf" -eq 0 ] || rc=1
$PY $RA/summarize_cwm_score.py > $RA/SUMMARY_CWM_SCORE_Q.md 2> $RA/summarize_cwm_score_q.log || rc=1
echo "run_qot_score rc=$rc $(date '+%F %T')"; exit "$rc"
