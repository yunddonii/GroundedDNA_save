#!/usr/bin/env bash
# Addendum PB-DEC: codon-only decoding on the global-first DNA (postbio_score.py --mode BIOG) for base, matched OFF and CB/CB2 finals; CPU pool;
# ends with "N of 45". RAW outputs are never written here.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=stageRA/postbio/decoding_BIOG
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
: > $O/jobs.txt
add() { local ds=$1 arm=$2 N=$3 src=$4; for s in 42 43 44; do d=$(awk -v ds=$ds -v a=${arm}_N$N -v s=$s '$1==ds && $2==a && $3==s {print $4}' $src | sort -u | head -1)
  [ -n "$d" ] && [ -d "$d/epoch_ckpt/$(printf e%03d $N)" ] || { echo "missing $ds $arm s$s"; continue; }; echo "$ds $d/epoch_ckpt/$(printf e%03d $N)" >> $O/jobs.txt; done; }
add coco V6c1fK64apG0PS 44 $B/eval_runs.txt; add nus V6fK64apG0PS 9 $B/eval_runs.txt; add flickr25k V6fK64apG0PS 9 $B/eval_runs.txt
add coco S2cK64G0OFF 44 $BPD/eval_runs.txt; add nus S2cK64G0OFF 9 $BPD/eval_runs.txt; add flickr25k S2condK64G0OFF 9 $BPD/eval_runs.txt
for a in V6c1fK64apG0PSAe15LA02 V6c1fK64apG0PSKN V6c1fK64apG0PSAe15LA02KN; do add coco $a 44 $B/eval_runs.txt; done
for ds in nus flickr25k; do for a in V6fK64apG0PSAe15LA02 V6fK64apG0PSKN V6fK64apG0PSAe15LA02KN; do add $ds $a 9 $B/eval_runs.txt; done; done
echo "jobs: $(wc -l < $O/jobs.txt) (expected 45)"
one() { local ds=$1 d=$2 n REF CAPF FIELD
  n="$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"
  case $ds in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; FIELD=C_other_object;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; FIELD=C_condition;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; FIELD=C_condition;; esac
  mkdir -p stageRA/postbio/decoding_BIOG/$ds; [ -s stageRA/postbio/decoding_BIOG/$ds/$n.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/postbio_score.py --mode BIOG -- \
    stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF \
    --out stageRA/postbio/decoding_BIOG/$ds/$n.json > stageRA/postbio/decoding_BIOG/$ds/$n.log 2>&1; }
export -f one; export PY C
xargs -P 12 -L 1 bash -c 'one "$0" "$1"' < $O/jobs.txt; rc=$?
n=$(ls $O/*/*.json 2>/dev/null | wc -l); f=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/*/*.log 2>/dev/null | wc -l)
echo "scored $n of 45; logs where BIOG never fired: $f"; [ "$n" -eq 45 ] && [ "$f" -eq 0 ] || rc=1
exit $rc
