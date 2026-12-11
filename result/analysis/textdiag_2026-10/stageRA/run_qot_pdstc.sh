#!/usr/bin/env bash
# Addendum PDSTC, reported reading (2026-10-29; copy of run_qot_pds2.sh with the PDSTC names and GPU placement from the training cells). Original: Addendum PDS, reported reading (2026-10-29; relaunch copy of run_qot_pds.sh with explicit GPU placement; from run_qot_pdt.sh): the PDS finals (Plan Detach + Selective Plan Distillation) (COCO N44 e044, seeds 42-44) scored by the
# unchanged post scorers through cwm_score.py in modes D (positive control), Q10, Q40. ONE process per GPU (step-3b lesson), per-job timeout.
# Outputs stageRA/cwm_<mode>_cocopdstc/{mideval,gstrat,slot,decoding}. Ends with "scored N of 9" counts, the patch-fired check and the summary
# (summarize_cwm_pds.py -> SUMMARY_CWM_PDS.md). Original header of run_qot_score.sh: Stage SOT step 3b, modes Q10 / Q40 on the v6 base finals.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
TD=$PWD; RA=$TD/stageRA; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
C=/home/yschoi/gdna_cache_dense
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
L=$RA/qot_pdstc_lists; mkdir -p $L; : > $L/jobs.txt
for s in 42 43 44; do
  m=( $R/*+mscoco_setting1_td1_coco_V6c1fK64apG0PSPDTSTC_N44_s$s$SUF ); [ ${#m[@]} -eq 1 ] && [ -d "${m[0]}" ] || { echo "expected one run dir for s$s, got ${m[*]}"; exit 1; }
  d=${m[0]}/epoch_ckpt/e044
  [ -s "$d/model_state_dict.pth" ] || { echo "missing $d"; exit 1; }
  for m in D Q10 Q40; do echo "coco $m $d" >> $L/jobs.txt; done
done
echo "jobs: $(wc -l < $L/jobs.txt) (expected 9 run-mode pairs x 4 scorers)"
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
one() {   # $1 ds, $2 mode, $3 epoch dir, $4 gpu
  local ds=$1 m=$2 d=$3 n r=0 REF=$C/mscoco_clip_tokens_s1_v6c1f CAPF=captions_axes_v6r3a.jsonl AXES=v6o FIELD=C_other_object
  export CUDA_VISIBLE_DEVICES=$4
  n=$(name "$d"); local O=$RA/cwm_${m}_cocopdstc; mkdir -p $O/mideval $O/gstrat $O/slot $O/decoding
  local W="$PY stageRA/cwm_score.py --mode $m --"
  [ -s $O/mideval/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1
  [ -s $O/gstrat/$n.json ] || timeout 7200 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 \
      --caption_file $REF/$CAPF --reference_text_cache $REF --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 3600 nice -n 10 $ENVR $W stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  [ -s $O/decoding/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action \
      --result_dir "$d" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || r=1
  [ $r -eq 0 ] || echo "scoring failed: $ds $m $n"; echo "done $m $n $(date '+%T')"; return $r; }
export -f one name; export RA PY ENVR C
# (PDSTC) explicit placement, one sparse-OT process per GPU: seed 42/43/44 on the GPU its training cell used (vpdstc_q0/1/2 logs), each
# started only when that GPU has no compute process (bounded 4 h).
RUNS=/data/yschoi/gdna_p3exec_authority/runs
gfree() { local u; u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1); ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u"; }
grp() {   # $1 seed, $2 gpu
  local r=0 t0; t0=$(date +%s); until gfree $2; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "GPU $2 not free for 4 h"; return 1; }; sleep 60; done
  echo "seed $1 on GPU $2 from $(date '+%T')"
  while read -r ds m d; do one $ds $m "$d" $2 || r=1; done < <(grep "_s$1+" $L/jobs.txt); return $r; }
G=(); for q in 0 1 2; do g=$(grep -m1 -o "gpu=[0-9]" $RUNS/vpdstc_q$q.log | cut -d= -f2); [ -n "$g" ] || { echo "no GPU recorded for vpdstc_q$q"; exit 1; }; G+=($g); done
[ $(printf "%s\n" "${G[@]}" | sort -u | wc -l) -eq 3 ] || { echo "the three cells did not use three distinct GPUs: ${G[*]}"; exit 1; }
rc=0; grp 42 ${G[0]} & p1=$!; grp 43 ${G[1]} & p2=$!; grp 44 ${G[2]} & p3=$!
for p in $p1 $p2 $p3; do wait "$p" || rc=1; done
for k in mideval gstrat slot decoding; do
  n=$(ls $RA/cwm_{D,Q10,Q40}_cocopdstc/$k/*.json 2>/dev/null | wc -l); echo "scored $k: $n of 9"; [ "$n" -eq 9 ] || rc=1
done
nf=$(grep -L "deployment router calls patched [1-9]" $RA/cwm_{Q10,Q40}_cocopdstc/*/*.log 2>/dev/null | wc -l); echo "patched-mode logs where the patch did not fire: $nf"; [ "$nf" -eq 0 ] || rc=1
$PY $RA/summarize_cwm_pdstc.py > $RA/SUMMARY_CWM_PDSTC.md 2> $RA/summarize_cwm_pdstc.log || rc=1
echo "run_qot_pdstc rc=$rc $(date '+%F %T')"; exit "$rc"
