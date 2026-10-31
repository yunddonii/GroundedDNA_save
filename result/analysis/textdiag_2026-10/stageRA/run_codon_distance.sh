#!/usr/bin/env bash
# Addendum PB-NEAR: codon-distance sharing on the global-first DNA for the v6 base and matched-OFF finals (3 datasets x 3 seeds); CPU pool; "N of 18".
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/postbio/near; mkdir -p $O/gstrat
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
: > $O/jobs.txt
add() { local ds=$1 arm=$2 N=$3 src=$4; for s in 42 43 44; do d=$(awk -v ds=$ds -v a=${arm}_N$N -v s=$s '$1==ds && $2==a && $3==s {print $4}' $src | sort -u | head -1)
  e=$d/epoch_ckpt/$(printf e%03d $N); [ -n "$d" ] && [ -d "$e" ] || { echo "missing $ds $arm s$s"; continue; }; echo "$ds $e" >> $O/jobs.txt; done; }
add coco V6c1fK64apG0PS 44 $B/eval_runs.txt; add nus V6fK64apG0PS 9 $B/eval_runs.txt; add flickr25k V6fK64apG0PS 9 $B/eval_runs.txt
add coco S2cK64G0OFF 44 $BPD/eval_runs.txt; add nus S2cK64G0OFF 9 $BPD/eval_runs.txt; add flickr25k S2condK64G0OFF 9 $BPD/eval_runs.txt
echo "jobs: $(wc -l < $O/jobs.txt) (expected 18)"
one() { local ds=$1 d=$2 n REF CAPF AXES EXTRA=""
  n="$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"
  case $ds in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; EXTRA="--extra_rows_from_caption_file";; esac
  [ -s stageRA/postbio/near/$n.json ] && return 0
  timeout 3600 nice -n 10 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/codon_distance_sharing.py \
    --dist_out stageRA/postbio/near/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA \
    --result_dir "$d" --out stageRA/postbio/near/gstrat/$n.json > stageRA/postbio/near/$n.log 2>&1; }
export -f one; export PY C
xargs -P 9 -L 1 bash -c 'one "$0" "$1"' < $O/jobs.txt; rc=$?
n=$(ls $O/*__e0[04][94].json 2>/dev/null | wc -l); echo "scored $n of 18"; [ "$n" -eq 18 ] || rc=1
exit $rc
