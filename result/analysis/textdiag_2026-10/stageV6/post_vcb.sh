#!/usr/bin/env bash
# Addendum CB scoring (2026-10-30): waits for the 12 CB cells (tmux vcb_q*), checks finite train losses, prunes best copies, then on the e044
# finals (12 CB + the 3 AA2 finals for the post-bio readings): global_stratified (pre-projection), slot_structure, codon_word_decoding,
# d7c_router_mass, and global_stratified on the bio-projected codes (current DP and global-first, stageRA/postbio_score.py), all CPU with a
# bounded pool; router readings (router_cb.sh, GPU); summarize_cb.py. Then (reported, after the summary) per-epoch gstrat + slot on every
# 5-epoch checkpoint. Counts "N of N" after every fan-out. Exits with the failing status.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; O=$V/vcb_coco; P=$TD/precheck; RA=$TD/stageRA
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
REF=$C/mscoco_clip_tokens_s1_v6c1f; CAP="--caption_file $REF/captions_axes_v6r3a.jsonl --reference_text_cache $REF"
ARMS="V6c1fK64apG0PSLA2_N44 V6c1fK64apG0PSLA2NP_N44 V6c1fK64apG0PSAe15LA02_N44 V6c1fK64apG0PSKN_N44"
rc=0; t0=$(date +%s)
until [ -s $V/n_queues_vcb.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the launcher"; exit 1; }; sleep 60; done
NQ=$(cat $V/n_queues_vcb.txt)
for q in $(seq 0 $((NQ - 1))); do
  until grep -q '^rc=' "$RUNS/vcb_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 43200 ] && { echo "TIMEOUT vcb_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/vcb_q$q.status" 2>/dev/null || { echo "vcb_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/slot $O/decoding $O/d7c $O/lists $RA/postbio/BIO/cb $RA/postbio/BIOG/cb
pat=$(echo "$ARMS" | tr ' ' '|')
awk -v pat="^($pat)\$" '$1 == "coco" && $2 ~ pat && $3 ~ /^(42|43|44)$/ {print $1, $2, $3, $4}' $B/eval_runs.txt | sort -u > $O/lists/runs.txt
echo "CB runs: $(wc -l < $O/lists/runs.txt) (expected 12)"; [ "$(wc -l < $O/lists/runs.txt)" -eq 12 ] || { echo "run count mismatch"; rc=1; }
env -u PYTHONPATH $PY - "$O/lists/runs.txt" <<'PYEOF' || { echo "CB: a non-finite train loss"; rc=1; }
import csv, math, sys
bad = []; runs = [l.split() for l in open(sys.argv[1])]
for ds, arm, seed, rd in runs:
    for r in csv.DictReader(open(rd + "/log.csv")):
        for k, v in r.items():
            if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v)):
                bad.append((arm, seed, r["epoch"], k))
print(f"CB finiteness: {len(runs)} runs checked, non-finite {len(bad)} {bad[:3]}"); sys.exit(1 if bad else 0)
PYEOF
for f in $(awk '{print $4}' $O/lists/runs.txt); do for b in $f/model_state_dict_best.pth; do [ -f "$b" ] || continue
  echo "$b $(sha256sum "$b" | cut -c1-16)" >> $B/pruned_best_checkpoints_20261030_cb.txt; rm -f "$b"; done; done
echo "disk after pruning best copies: $(df -h --output=avail /home | tail -1)"
: > $O/lists/finals.txt
while read -r ds arm seed rd; do e=$rd/epoch_ckpt/e044; [ -d "$e" ] || { echo "missing final $e"; rc=1; continue; }; echo "cb $e" >> $O/lists/finals.txt; done < $O/lists/runs.txt
awk '$1 == "coco" && $2 == "V6c1fK64apG0PSAe15_N44" && $3 ~ /^(42|43|44)$/ {print "aa2", $4 "/epoch_ckpt/e044"}' $B/eval_runs.txt | sort -u >> $O/lists/finals.txt
echo "finals to score: $(wc -l < $O/lists/finals.txt) (expected 15)"
name() { echo "$(basename "$(dirname "$(dirname "$1")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$1")"; }
job() {   # $1 kind, $2 epoch dir
  local k=$1 d=$2 n; n=$(name "$d")
  case $k in
    gstrat) [ -s $O/gstrat/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $P/global_stratified.py --axes v6o --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1;;
    slot) [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1;;
    decoding) [ -s $O/decoding/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field C_other_object --slot3_field C_action --result_dir "$d" --caption_file $REF/captions_axes_v6r3a.jsonl --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1;;
    d7c) [ -s $O/d7c/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out $O/d7c/$n.json "$d" > $O/d7c/$n.log 2>&1;;
    BIO|BIOG) [ -s $RA/postbio/$k/cb/$n.json ] || timeout 3600 nice -n 10 $ENVR $PY $RA/postbio_score.py --mode $k -- $P/global_stratified.py --axes v6o --boot 200 --oracle_mix 0.0 1.0 $CAP --result_dir "$d" --out $RA/postbio/$k/cb/$n.json > $RA/postbio/$k/cb/$n.log 2>&1;;
  esac || { echo "scoring failed: $k $n"; return 1; }; }
export -f job name; export O P TD S PY ENVR CAP REF RA
: > $O/lists/jobs.txt
while read -r src d; do
  if [ $src = cb ]; then for k in gstrat slot decoding d7c BIO BIOG; do echo "$k $d" >> $O/lists/jobs.txt; done
  else for k in BIO BIOG; do echo "$k $d" >> $O/lists/jobs.txt; done; fi
done < $O/lists/finals.txt
echo "jobs: $(wc -l < $O/lists/jobs.txt) (expected 78)"
xargs -P 24 -L 1 bash -c 'job "$0" "$1"' < $O/lists/jobs.txt || rc=1
for k in gstrat slot decoding d7c; do n=$(ls $O/$k/*_N44_s4[234]__e044.json 2>/dev/null | wc -l); echo "scored $k: $n of 12"; [ "$n" -eq 12 ] || rc=1; done
for k in BIO BIOG; do n=$(ls $RA/postbio/$k/cb/*.json 2>/dev/null | wc -l); echo "scored post-bio $k: $n of 15"; [ "$n" -eq 15 ] || rc=1; done
bash $V/router_cb.sh || rc=1
$PY $V/summarize_cb.py > $V/summarize_cb_coco.log 2>&1 || rc=1
cat $V/summarize_cb_coco.log | head -20
echo "post_vcb main summary rc=$rc $(date '+%F %T')"
for x in gstrat slot decoding d7c lists; do mkdir -p $B/vcb_coco/$x; cp $O/$x/*.json $O/$x/*.txt $B/vcb_coco/$x/ 2>/dev/null; done
cp $V/SUMMARY_CB_COCO.md $V/summary_cb_coco.json $V/summarize_cb_coco.log $V/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt ) && echo "trainer source digests unchanged since the amendment-19 pin: yes" || { echo "source digests changed: NO"; rc=1; }
# (reported) per-epoch sensitivity: gstrat + slot on every 5-epoch checkpoint of the CB runs
: > $O/lists/epochs.txt
while read -r ds arm seed rd; do for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do [ -d "$e" ] && [ "$(basename $e)" != e044 ] && { echo "gstrat $e"; echo "slot $e"; } >> $O/lists/epochs.txt; done; done < $O/lists/runs.txt
xargs -P 24 -L 1 bash -c 'job "$0" "$1"' < $O/lists/epochs.txt || rc=1
ne=$(awk '$1 == "gstrat"' $O/lists/epochs.txt | wc -l); ng=$(( $(ls $O/gstrat/*.json | wc -l) - 12 )); echo "per-epoch gstrat: $ng of $ne"; [ "$ng" -eq "$ne" ] || rc=1
echo "post_vcb rc=$rc $(date '+%F %T')"; exit "$rc"
