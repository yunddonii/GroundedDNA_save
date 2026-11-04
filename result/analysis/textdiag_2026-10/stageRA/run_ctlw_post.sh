#!/usr/bin/env bash
# Addendum CTLW scoring (2026-11-01): waits for the three COCO OFF-W15 cells; scores their finals on the global-first DNA (offline_mideval and
# codon_word_decoding under postbio BIOG, codon_distance_sharing incl. global_stratified, collision_decomp); label nMI (P4) for T10W15 x 3 and OFF-W15 x 3
# under postbio BIOG; then summarize_ctlw.py. CPU; bounded waits; "N of N"; exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; C=/home/yschoi/gdna_cache_dense; O=stageRA/ctlw; R=/home/yschoi/GroundedDNA/result; RUNS=/data/yschoi/gdna_p3exec_authority/runs
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl
rc=0; t0=$(date +%s)
for s in 42 43 44; do
  until grep -q '^rc=' $RUNS/ctlw_$s.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT ctlw_$s"; exit 1; }; sleep 60; done
  grep -q '^rc=0' $RUNS/ctlw_$s.status || { echo "ctlw_$s rc != 0"; rc=1; }
done
: > $O/runs.txt
for s in 42 43 44; do d=$(ls -d $R/*_td1_coco_S2cK64G0OFFW15_N44_s${s}+bs* 2>/dev/null | head -1)/epoch_ckpt/e044
  [ -d "$d" ] && echo "coco_OFFW15_s$s $d" >> $O/runs.txt || { echo "missing final OFFW15 s$s"; rc=1; }; done
echo "finals: $(wc -l < $O/runs.txt) of 3"
one() { local n=$1 d=$2 k=$3 o=$O/out/$3; mkdir -p $o $o/gstrat; [ -s $o/$n.json ] && return 0
  case $k in
    mideval) timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
    decoding) timeout 3600 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field C_other_object --slot3_field C_action --result_dir $d --caption_file $REF/$CAPF --out $o/$n.json > $o/$n.log 2>&1;;
    near) timeout 3600 nice -n 10 $ENVR $PY stageRA/codon_distance_sharing.py --dist_out $o/$n.json -- --axes v6o --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    collision) timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;
  esac; }
export -f one; export PY ENVR O REF CAPF
: > $O/jobs.txt; while read -r n d; do for k in mideval decoding near collision; do echo "$n $d $k" >> $O/jobs.txt; done; done < $O/runs.txt
RS=""; for s in 42 43 44; do RS="$RS $(grep -E "^coco .*LT10W15_N44_s${s}\+" stageV6/vlam_lists/finals.txt | awk '{print $2}')"; done
while read -r n d; do RS="$RS $d"; done < $O/runs.txt
( [ -s $O/labelnmi_coco.json ] || timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/diag6/label_code_nmi.py --dataset coco --runs $RS --out $O/labelnmi_coco.json > $O/labelnmi_coco.log 2>&1 ) & lp=$!
xargs -P 12 -L 1 bash -c 'one "$0" "$1" "$2"' < $O/jobs.txt || rc=1
wait $lp || rc=1
for k in mideval decoding near collision; do n=$(ls $O/out/$k/coco_OFFW15_s4[234].json 2>/dev/null | wc -l); echo "scored $k: $n of 3"; [ "$n" -eq 3 ] || rc=1; done
[ -s $O/labelnmi_coco.json ] && echo "label nMI: 6 runs file present" || { echo "label nMI missing"; rc=1; }
f=$(grep -L "mode BIOG: deployment forwards [1-9]" $O/out/{mideval,decoding}/*.log $O/labelnmi_coco.log 2>/dev/null | wc -l); echo "BIOG wrapper logs without deployment forwards: $f"; [ "$f" -eq 0 ] || rc=1
( cd /home/yschoi/gdna_textdiag && sha256sum -c --quiet result/analysis/textdiag_2026-10/stageV6/SOURCE_DIGESTS_amend21.txt ) && echo "amend21 still holds" || { echo "source changed since amend21"; rc=1; }
$PY stageRA/summarize_ctlw.py > $O/summarize_ctlw.log 2>&1 || rc=1; tail -6 $O/summarize_ctlw.log
echo "ctlw_post rc=$rc $(date '+%F %T')"; exit "$rc"
