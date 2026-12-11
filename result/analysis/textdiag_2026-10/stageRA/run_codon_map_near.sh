#!/usr/bin/env bash
# Addendum GATE G7 (supervision request 2026-10-31): near-codon sharing on the re-mapped global-first DNA, after run_codon_map.sh finishes.
# codon_map.py score wraps codon_distance_sharing.py (whose own projection is a no-op on already valid codes); 9 runs x REPAIR-all / GEOM-all / GEOM-global.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
R=/data/yschoi/gdna_p3exec_authority/runs; t0=$(date +%s)
until grep -q '^rc=' $R/codon_map.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for codon_map"; exit 1; }; sleep 30; done
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/codonmap
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
: > $O/jobs_near.txt
while read -r ds s d; do for v in "REPAIR all" "GEOM all" "GEOM global"; do echo "$ds $s $d $v" >> $O/jobs_near.txt; done; done < $O/runs.txt
one() { local ds=$1 s=$2 d=$3 v=$4 sl=$5 REF CAPF AXES EXTRA="" o n
  case $ds in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; EXTRA="--extra_rows_from_caption_file";; esac
  o=stageRA/codonmap/out/${v}_${sl}/near; mkdir -p $o/gstrat; n=${ds}_base_s$s; [ -s $o/$n.json ] && return 0
  timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_map.py score --map stageRA/codonmap/${ds}_base_s$s.npz --variant $v --slots $sl -- \
    stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF \
    --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1; }
export -f one; export PY C ENVR
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2" "$3" "$4"' < $O/jobs_near.txt; rc=$?
n=$(ls $O/out/*/near/*_base_s4[234].json 2>/dev/null | wc -l); echo "near scored $n of 27"; [ "$n" -eq 27 ] || rc=1
exit $rc
