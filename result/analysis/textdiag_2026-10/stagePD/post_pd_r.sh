# Addendum R scoring (2026-10-21): the 9 CLIP-style-adapter runs, with the scorers and tables of addendum P / Q (own deployed routing):
# per epoch checkpoint gstrat + slot structure; final checkpoint matrix + decoding; label nMI on the finals. Reducer summarize_pd_r.py
# compares with the same-seed K64apG0 base (scores already in p_<ds>/) and the matched OFF.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_r.txt ]; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT waiting for the chain"; exit 1; }; sleep 60; done
for q in 0 1 2 3 4 5; do
  until grep -q '^rc=' "$RUNS/pdr_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 43200 ] && { echo "TIMEOUT pdr_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdr_q$q.status" 2>/dev/null || { echo "pdr_q$q rc != 0"; rc=1; }
done
JOBS=$S/r_jobs.txt; : > $JOBS
for DS in nus flickr25k coco; do
  case $DS in
    nus)       RDS=nuswide;   SUF=s2cond; CAPF=captions_s2v3v5d.jsonl; AXES=s2c; SLOT2=condition; FIELD=C_condition; ARM=S2condK64apG0CA_N9; N=9; EXTRA="";;
    flickr25k) RDS=flickr25k; SUF=s2cond; CAPF=captions_s2v3v5d.jsonl; AXES=s2c; SLOT2=condition; FIELD=C_condition; ARM=S2condK64apG0CA_N9; N=9; EXTRA="--extra_rows_from_caption_file";;
    coco)      RDS=mscoco;    SUF=s2list; CAPF=captions_s2v3v5p.jsonl; AXES=s2l; SLOT2=list;      FIELD=C_other_things; ARM=S2listK64apG0CA_N44; N=44; EXTRA="";;
  esac
  REF=$C/${RDS}_clip_tokens_s1_$SUF; CAP="--caption_file $REF/$CAPF --reference_text_cache $REF"; O=$S/r_$DS
  mkdir -p $O/gstrat $O/slot $O/matrix $O/decoding $O/labelnmi $O/lists
  awk -v ds=$DS -v a=$ARM '$1 == ds && $2 == a && $3 ~ /^(42|43|44)$/ {print $4}' $B/eval_runs.txt | sort -u > $O/lists/runs.txt
  echo "$DS runs: $(wc -l < $O/lists/runs.txt)"; [ "$(wc -l < $O/lists/runs.txt)" -eq 3 ] || { echo "$DS: expected 3 runs"; rc=1; }
  : > $O/lists/finals.txt
  while read -r rd; do
    for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do
      [ -d "$e" ] || continue
      n="$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$e")"
      echo "[ -s $O/gstrat/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $P/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir $e --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1" >> $JOBS
      echo "[ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json $e > $O/slot/$n.log 2>&1" >> $JOBS
    done
    e=$(printf "%s/epoch_ckpt/e%03d" "$rd" "$N"); [ -d "$e" ] || { echo "missing $e"; rc=1; continue; }; echo "$e" >> $O/lists/finals.txt
    n="$(basename "$rd" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$e")"
    echo "[ -s $O/matrix/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --slot2 $SLOT2 --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir $e --out $O/matrix/$n.json > $O/matrix/$n.log 2>&1" >> $JOBS
    echo "[ -s $O/decoding/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field $FIELD --result_dir $e --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1" >> $JOBS
  done < $O/lists/runs.txt
  echo "[ -s $O/labelnmi/labelnmi.json ] || timeout 7200 nice -n 10 $ENVR $PY $S/diag6/label_code_nmi.py --dataset $DS --runs $(tr '\n' ' ' < $O/lists/finals.txt) --out $O/labelnmi/labelnmi.json > $O/labelnmi/labelnmi.log 2>&1" >> $JOBS
done
echo "jobs: $(wc -l < $JOBS)"
xargs -P 12 -I{} -d '\n' bash -c '{}' < $JOBS || rc=1
for DS in nus flickr25k coco; do O=$S/r_$DS
  ne=$(grep -c "r_$DS/gstrat" $JOBS); ng=$(ls $O/gstrat/*.json 2>/dev/null | wc -l); nm=$(ls $O/matrix/*.json 2>/dev/null | wc -l); nd=$(ls $O/decoding/*.json 2>/dev/null | wc -l)
  echo "$DS: gstrat $ng of $ne, matrix $nm of 3, decoding $nd of 3, labelnmi $([ -s $O/labelnmi/labelnmi.json ] && echo 1 || echo 0) of 1"
  [ "$ng" -eq "$ne" ] && [ "$nm" -eq 3 ] && [ "$nd" -eq 3 ] && [ -s $O/labelnmi/labelnmi.json ] || rc=1
done
$PY $S/summarize_pd_r.py > $S/summarize_pd_r.log 2>&1 || rc=1
for DS in nus flickr25k coco; do for x in gstrat slot matrix decoding labelnmi lists; do mkdir -p $B/r_$DS/$x; cp $S/r_$DS/$x/*.json $S/r_$DS/$x/*.txt $B/r_$DS/$x/ 2>/dev/null; done; done
cp $S/SUMMARY_R.md $S/summary_pd_r.json $S/summarize_pd_r.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $S/SOURCE_DIGESTS_amend9.txt $B/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend9.txt > $S/source_digest_recheck_r.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-9 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_r.txt
[ $d -eq 0 ] || rc=1; cp $S/source_digest_recheck_r.txt $B/
echo "post_pd_r rc=$rc $(date '+%F %T')"; exit "$rc"
