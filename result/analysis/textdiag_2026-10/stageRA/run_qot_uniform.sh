#!/usr/bin/env bash
# Addendum UA (2026-10-30, plan v5 stage A): uniform deployment screen on existing finals, no training. Jobs: v6 base Q20 and D3 x {D, Q10, Q20, Q40}
# on COCO N44 / NUS N9 / Flickr N9, seeds 42-44 (45 run-mode pairs x 4 unchanged scorers through cwm_score.py). ONE process per GPU: six queues,
# longest-first greedy by an estimated cost; per-scorer timeout. Ends with output counts and the patch-fired check. Exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
TD=$PWD; RA=$TD/stageRA; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; SUF="+bs+64+e+60+proj_lr+0.001"
C=/home/yschoi/gdna_cache_dense; ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 GDNA_NUM_SEMANTIC_PARTS=5"
mapfile -t GPUS < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#GPUS[@]} -ge 1 ] || { echo "no free GPU"; exit 1; }; echo "free GPUs: ${GPUS[*]} $(date '+%F %T')"
L=$RA/qot_uniform_lists; mkdir -p $L; : > $L/jobs.txt
ep() { local d; d=$(ls -d $R/*+$1_s$2$SUF 2>/dev/null); [ $(echo "$d" | wc -l) -eq 1 ] && [ -n "$d" ] || { echo "run dir for $1 s$2: '$d'" >&2; return 1; }; printf "%s/epoch_ckpt/e%03d" "$d" "$3"; }
cost() { case "$1:$2" in coco:D) echo 10;; coco:*) echo 50;; nus:D) echo 8;; nus:*) echo 37;; flickr25k:D) echo 6;; *) echo 25;; esac; }
for s in 42 43 44; do
  for spec in "coco|mscoco_setting1_td1_coco|V6c1fK64apG0PS|44" "nus|nuswide_setting1_td1_nus|V6fK64apG0PS|9" "flickr25k|flickr25k_setting1_td1_flickr|V6fK64apG0PS|9"; do
    IFS='|' read -r ds pre arm N <<< "$spec"
    b=$(ep ${pre}_${arm}_N$N $s $N) || exit 1; d3=$(ep ${pre}_${arm}S_N$N $s $N) || exit 1
    for f in "$b" "$d3"; do [ -s "$f/model_state_dict.pth" ] || { echo "missing $f"; exit 1; }; done
    echo "$(cost $ds Q20) $ds Q20 $ds $b" >> $L/jobs.txt
    for m in D Q10 Q20 Q40; do echo "$(cost $ds $m) $ds $m ${ds}d3 $d3" >> $L/jobs.txt; done
  done
done
echo "jobs: $(wc -l < $L/jobs.txt) (expected 45)"; [ "$(wc -l < $L/jobs.txt)" -eq 45 ] || exit 1
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
one() {   # $1 ds, $2 mode, $3 out suffix, $4 epoch dir, $5 gpu
  local ds=$1 m=$2 sx=$3 d=$4 n r=0 REF CAPF AXES FIELD EXTRA=""; export CUDA_VISIBLE_DEVICES=$5
  case $ds in
    coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";;
  esac
  n=$(name "$d"); local O=$RA/cwm_${m}_$sx; mkdir -p $O/mideval $O/gstrat $O/slot $O/decoding
  local W="$PY stageRA/cwm_score.py --mode $m --"
  [ -s $O/mideval/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1
  [ -s $O/gstrat/$n.json ] || timeout 7200 nice -n 10 $ENVR $W precheck/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 \
      --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 3600 nice -n 10 $ENVR $W stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  [ -s $O/decoding/$n.json ] || timeout 7200 nice -n 10 $ENVR $W stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action \
      --result_dir "$d" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || r=1
  [ $r -eq 0 ] || echo "scoring failed: $ds $m $sx $n"; echo "done $m $sx $n $(date '+%T')"; return $r; }
export -f one name; export RA PY ENVR C
# longest-first greedy into one queue per free GPU
python3 - "$L" "${#GPUS[@]}" <<'PY'
import sys
L, k = sys.argv[1], int(sys.argv[2])
jobs = sorted((l.split() for l in open(f"{L}/jobs.txt")), key=lambda j: -int(j[0]))
load = [0] * k; q = [[] for _ in range(k)]
for j in jobs:
    i = load.index(min(load)); load[i] += int(j[0]); q[i].append(" ".join(j[1:]))
for i in range(k):
    open(f"{L}/queue_{i}.txt", "w").write("\n".join(q[i]) + "\n")
print("queue loads (est. min):", load)
PY
rc=0; pids=(); for i in $(seq 0 $(( ${#GPUS[@]} - 1 ))); do g=${GPUS[$i]}
  ( r=0; while read -r ds m sx d; do [ -n "$ds" ] || continue; one $ds $m $sx "$d" $g || r=1; done < $L/queue_$i.txt; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for k in mideval gstrat slot decoding; do
  n=$(ls $RA/cwm_Q20_{coco,nus,flickr25k}/$k/*.json $RA/cwm_{D,Q10,Q20,Q40}_{coco,nus,flickr25k}d3/$k/*.json 2>/dev/null | wc -l); echo "scored $k: $n of 45"; [ "$n" -eq 45 ] || rc=1
done
nf=$(grep -L "deployment router calls patched [1-9]" $RA/cwm_Q20_{coco,nus,flickr25k}/*/*.log $RA/cwm_{Q10,Q20,Q40}_{coco,nus,flickr25k}d3/*/*.log 2>/dev/null | wc -l)
echo "patched-mode logs where the patch did not fire: $nf"; [ "$nf" -eq 0 ] || rc=1
echo "run_qot_uniform rc=$rc $(date '+%F %T')"; exit "$rc"
