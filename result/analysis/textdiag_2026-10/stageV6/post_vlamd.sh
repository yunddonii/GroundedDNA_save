#!/usr/bin/env bash
# Addendum LAMD scoring (2026-10-31; copy of post_vlam.sh: the 36 per-dataset loss-weight cells, plus val mAP@R on the global-first DNA): waits for the 36 LAMD cells (tmux vlamd_q*), checks finite train losses,
# prunes best copies, then on the finals (COCO e044, NUS / Flickr e009): global_stratified (dataset axes), slot_structure, codon_word_decoding
# (dataset slot-2 field), COCO d7c, and global_stratified on the global-first DNA (postbio BIOG; BIO reported too) -- CPU pool; BIOG offline_mideval (selection input); summarize_lamd.py.
# Then (reported) per-epoch gstrat + slot on every 5-epoch checkpoint. "N of N" after every fan-out. Exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; P=$TD/precheck; RA=$TD/stageRA
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $V/n_queues_vlamd.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the launcher"; exit 1; }; sleep 60; done
for q in $(seq 0 11); do
  until grep -q '^rc=' "$RUNS/vlamd_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 43200 ] && { echo "TIMEOUT vlamd_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/vlamd_q$q.status" 2>/dev/null || { echo "vlamd_q$q rc != 0"; rc=1; }
done
L=$V/vlamd_lists; mkdir -p $L
awk '($1 == "coco" && $2 ~ /^V6c1fK64apG0PSL(CBH|CBL|THH|TMH)_N44$/) || (($1 == "nus" || $1 == "flickr25k") && $2 ~ /^V6fK64apG0PSL(CBH|CBL|THH|TMH)_N9$/) {if ($3 ~ /^(42|43|44)$/) print $1, $2, $3, $4}' $B/eval_runs.txt | sort -u > $L/runs.txt
echo "LAMD runs: $(wc -l < $L/runs.txt) (expected 36)"; [ "$(wc -l < $L/runs.txt)" -eq 36 ] || { echo "run count mismatch"; rc=1; }
env -u PYTHONPATH $PY - "$L/runs.txt" <<'PYEOF' || { echo "LAMD: a non-finite train loss"; rc=1; }
import csv, math, sys
bad = []; runs = [l.split() for l in open(sys.argv[1])]
for ds, arm, seed, rd in runs:
    for r in csv.DictReader(open(rd + "/log.csv")):
        for k, v in r.items():
            if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v)):
                bad.append((ds, arm, seed, r["epoch"], k))
print(f"LAMD finiteness: {len(runs)} runs checked, non-finite {len(bad)} {bad[:3]}"); sys.exit(1 if bad else 0)
PYEOF
for f in $(awk '{print $4}' $L/runs.txt); do [ -f "$f/model_state_dict_best.pth" ] || continue
  echo "$f/model_state_dict_best.pth $(sha256sum "$f/model_state_dict_best.pth" | cut -c1-16)" >> $B/pruned_best_checkpoints_20261031_lamd.txt; rm -f "$f/model_state_dict_best.pth"; done
echo "disk after pruning best copies: $(df -h --output=avail /home | tail -1)"
: > $L/finals.txt
while read -r ds arm seed rd; do N=$(echo "$arm" | sed -E 's/.*_N([0-9]+)$/\1/'); e=$(printf "%s/epoch_ckpt/e%03d" "$rd" "$N")
  [ -d "$e" ] || { echo "missing final $e"; rc=1; continue; }; echo "$ds $e" >> $L/finals.txt; done < $L/runs.txt
echo "finals: $(wc -l < $L/finals.txt) of 36"
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
job() {   # $1 kind, $2 dataset, $3 epoch dir
  local k=$1 ds=$2 d=$3 n O REF CAPF AXES FIELD EXTRA=""; n=$(name "$d"); O=$V/vlamd_$ds
  case $ds in
    coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object;;
    nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition;;
    flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";;
  esac
  local CAP="--caption_file $REF/$CAPF --reference_text_cache $REF"; mkdir -p $O/gstrat $O/slot $O/decoding $O/d7c $RA/postbio/BIO/lamd $RA/postbio/BIOG/lamd $RA/postbio/mideval_lamd
  case $k in
    gstrat) [ -s $O/gstrat/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $P/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1;;
    slot) [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1;;
    decoding) [ -s $O/decoding/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1;;
    d7c) [ -s $O/d7c/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out $O/d7c/$n.json "$d" > $O/d7c/$n.log 2>&1;;
    decBIOG) mkdir -p $RA/postbio/decoding_BIOG/$ds; [ -s $RA/postbio/decoding_BIOG/$ds/$n.json ] || timeout 3600 nice -n 10 $ENVR $PY $RA/postbio_score.py --mode BIOG -- $S/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out $RA/postbio/decoding_BIOG/$ds/$n.json > $RA/postbio/decoding_BIOG/$ds/$n.log 2>&1;;
    mideval) [ -s $RA/postbio/mideval_lamd/${n}_BIOG.json ] || timeout 7200 nice -n 10 $ENVR $PY $RA/postbio_score.py --mode BIOG -- $TD/stagePD/offline_mideval.py --result_dir "$d" --out $RA/postbio/mideval_lamd/${n}_BIOG.json > $RA/postbio/mideval_lamd/${n}_BIOG.log 2>&1;;
    BIO|BIOG) [ -s $RA/postbio/$k/lamd/$n.json ] || timeout 3600 nice -n 10 $ENVR $PY $RA/postbio_score.py --mode $k -- $P/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir "$d" --out $RA/postbio/$k/lamd/$n.json > $RA/postbio/$k/lamd/$n.log 2>&1;;
  esac || { echo "scoring failed: $k $ds $n"; return 1; }; }
export -f job name; export V P TD S PY ENVR C RA
: > $L/jobs.txt
while read -r ds d; do for k in gstrat slot decoding decBIOG BIO BIOG mideval; do echo "$k $ds $d" >> $L/jobs.txt; done; [ $ds = coco ] && echo "d7c $ds $d" >> $L/jobs.txt; done < $L/finals.txt
echo "jobs: $(wc -l < $L/jobs.txt) (expected 264)"
xargs -P 24 -L 1 bash -c 'job "$0" "$1" "$2"' < $L/jobs.txt || rc=1
for k in gstrat slot decoding; do n=$(ls $V/vlamd_{coco,nus,flickr25k}/$k/*__e0[04][94].json 2>/dev/null | wc -l); echo "scored $k: $n of 36"; [ "$n" -eq 36 ] || rc=1; done
nd=$(ls $RA/postbio/decoding_BIOG/{coco,nus,flickr25k}/*L{CBH,CBL,THH,TMH}_N*.json 2>/dev/null | wc -l); echo "scored BIOG decoding: $nd of 36"; [ "$nd" -eq 36 ] || rc=1
for k in BIO BIOG; do n=$(ls $RA/postbio/$k/lamd/*.json 2>/dev/null | wc -l); echo "scored post-bio $k: $n of 36"; [ "$n" -eq 36 ] || rc=1; done
nm=$(ls $RA/postbio/mideval_lamd/*_BIOG.json 2>/dev/null | wc -l); nf=$(grep -L "mode BIOG: deployment forwards [1-9]" $RA/postbio/mideval_lamd/*_BIOG.log 2>/dev/null | wc -l)
echo "scored BIOG val mAP@R: $nm of 36; logs where BIOG never applied: $nf"; [ "$nm" -eq 36 ] && [ "$nf" -eq 0 ] || rc=1
nl=$(ls $RA/postbio/mideval_lam/*_BIOG.json 2>/dev/null | wc -l); echo "LAM BIOG val mAP@R present: $nl of 27"; [ "$nl" -eq 27 ] || rc=1
$PY $V/summarize_lamd.py > $V/summarize_lamd.log 2>&1 || rc=1
tail -3 $V/summarize_lamd.log
echo "post_vlamd main summary rc=$rc $(date '+%F %T')"
mkdir -p $B/vlamd; cp -r $V/vlamd_coco $V/vlamd_nus $V/vlamd_flickr25k $L $B/vlamd/ 2>/dev/null; cp $V/SUMMARY_LAMD.md $V/summary_lamd.json $V/summarize_lamd.log $V/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $V/SOURCE_DIGESTS_amend20.txt ) && echo "trainer source digests unchanged since the amendment-20 pin: yes" || { echo "source digests changed: NO"; rc=1; }
: > $L/epochs.txt
while read -r ds arm seed rd; do N=$(echo "$arm" | sed -E 's/.*_N([0-9]+)$/\1/'); fe=$(printf "e%03d" "$N")
  for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do [ -d "$e" ] && [ "$(basename $e)" != "$fe" ] && { echo "gstrat $ds $e"; echo "slot $ds $e"; } >> $L/epochs.txt; done; done < $L/runs.txt
xargs -P 24 -L 1 bash -c 'job "$0" "$1" "$2"' < $L/epochs.txt || rc=1
ne=$(awk '$1 == "gstrat"' $L/epochs.txt | wc -l); echo "per-epoch gstrat jobs: $ne (outputs counted in the per-dataset folders)"
echo "post_vlamd rc=$rc $(date '+%F %T')"; exit "$rc"
