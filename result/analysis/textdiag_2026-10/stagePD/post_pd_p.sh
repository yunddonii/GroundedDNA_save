# Addendum P scoring (2026-10-20): `post_pd_p.sh nus|coco`. Waits for the dataset's queues, then scores into stagePD/p_<ds>/:
#  per epoch checkpoint of the new K64apG0 runs (student + codebook-mean sibling) and of the reused matched-OFF runs (one routing):
#    global-stratified A3 with the slot-2 table of the new axis and the NEW cache as reference (OFF codes do not read captions), slot
#    structure, label-codon agreement, (COCO) router mass; d4d6 / mask_diag for the student, offline mid-eval for codebook-mean;
#  final checkpoints: slot x axis matrix (all runs incl. the permuted ones), codon -> word decoding (K64apG0 + OFF), label nMI per slot (P4);
#  permuted runs: matrix + slot structure per checkpoint. Count checks after every fan-out; reducer summarize_pd_p.py.
set -u
DS=${1:?nus|coco|flickr25k}
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; O=$S/p_$DS; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
case $DS in
  nus)  RDS=nuswide; SUF=s2cond; CAPF=captions_s2v3v5d.jsonl; AXES=s2c; SLOT2=condition; FIELD=C_condition
        NEWARMS="S2condK64apG0_N9 S2condK64apG0_N14"; PARM="S2condK64apG0P_N9"; OFFARMS="S2cK64G0OFF_N9 S2cK64G0OFF_N14"; NQ=6; NEXP=15;;
  coco) RDS=mscoco; SUF=s2list; CAPF=captions_s2v3v5p.jsonl; AXES=s2l; SLOT2=list; FIELD=C_other_things
        NEWARMS="S2listK64apG0_N44 S2listK64apG0_N39"; PARM="S2listK64apG0P_N44"; OFFARMS="S2cK64G0OFF_N44"; NQ=9; NEXP=12;;
  flickr25k) RDS=flickr25k; SUF=s2cond; CAPF=captions_s2v3v5d.jsonl; AXES=s2c; SLOT2=condition; FIELD=C_condition   # addendum Q
        NEWARMS="S2condK64apG0_N4 S2condK64apG0_N9"; PARM="S2condK64apG0P_N4"; OFFARMS="S2condK64G0OFF_N4 S2condK64G0OFF_N9"; NQ=6; NEXP=15;;
  *) echo "unknown dataset $DS"; exit 2;;
esac
REF=$C/${RDS}_clip_tokens_s1_$SUF; CAP="--caption_file $REF/$CAPF --reference_text_cache $REF"
EXTRA=""; [ $DS = flickr25k ] && EXTRA="--extra_rows_from_caption_file"   # Flickr: 500 held-out + 1,500 captioned eval-DB rows, as in addendum L
[ -s $REF/$CAPF ] && [ -s $REF/SLOT_MAP.json ] || { echo "reference cache missing: $REF"; exit 1; }
rc=0; t0=$(date +%s)
until [ -s $S/n_queues_p_$DS.txt ]; do [ $(( $(date +%s) - t0 )) -gt 28800 ] && { echo "TIMEOUT waiting for the launcher"; exit 1; }; sleep 60; done
for q in $(seq 0 $((NQ - 1))); do
  until grep -q '^rc=' "$RUNS/pdp_${DS}_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 86400 ] && { echo "TIMEOUT pdp_${DS}_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/pdp_${DS}_q$q.status" 2>/dev/null || { echo "pdp_${DS}_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/d4d6 $O/labels $O/slot $O/d7c $O/mask_diag $O/mideval $O/lists $O/matrix $O/decoding $O/labelnmi
pat=$(echo "$NEWARMS $PARM $OFFARMS" | tr ' ' '|')
awk -v ds=$DS -v pat="^($pat)\$" '$1 == ds && $2 ~ pat && $3 ~ /^(42|43|44)$/ {print $1, $2, $3, $4}' $B/eval_runs.txt | sort -u > $O/lists/runs.txt
echo "P $DS runs: $(wc -l < $O/lists/runs.txt) (expected $NEXP)"; [ "$(wc -l < $O/lists/runs.txt)" -eq $NEXP ] || { echo "run count mismatch"; rc=1; }
: > $O/lists/dirs.txt
while read -r ds arm seed rd; do
  for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do
    [ -d "$e" ] || continue; cb="${e}_cb"
    if [ "$arm" = "$PARM" ]; then echo "$ds $e perm" >> $O/lists/dirs.txt; continue; fi
    if grep -qE '^disable_text_supervision-*True$' "$e/args.txt"; then echo "$ds $e off" >> $O/lists/dirs.txt; continue; fi
    if [ ! -s "$cb/model_state_dict.pth" ]; then
      mkdir -p "$cb"; ln -f "$e/model_state_dict.pth" "$cb/model_state_dict.pth"; cp "$e/model_state_dict.pth.runtime.json" "$cb/"
      grep -v -E "^(free_router|lambda_plan_distill|plan_distill_target|free_router_freeze_epoch|lambda_anchor_distill)-" "$e/args.txt" > "$cb/args.txt"
    fi
    echo "$ds $e student" >> $O/lists/dirs.txt; echo "$ds $cb cbmean" >> $O/lists/dirs.txt
  done
done < $O/lists/runs.txt
echo "epoch directories to score: $(wc -l < $O/lists/dirs.txt)"
name() { local d=$1; echo "$(basename "$(dirname "$(dirname "$d")")" | sed -E 's/^[0-9]+\+//; s/\+bs.*$//')__$(basename "$d")"; }
score_one() {   # $1 ds, $2 dir, $3 routing
  local ds=$1 d=$2 rt=$3 n; n=$(name "$d"); local r=0
  if [ $rt = perm ]; then
    [ -s $O/matrix/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --slot2 $SLOT2 --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir "$d" --out $O/matrix/$n.json > $O/matrix/$n.log 2>&1 || r=1
    [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
    [ $r -eq 0 ] || echo "scoring failed: $n"; return $r
  fi
  [ -s $O/gstrat/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $P/global_stratified.py --axes $AXES --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir "$d" --out $O/gstrat/$n.json > $O/gstrat/$n.log 2>&1 || r=1
  [ $rt = off ] || [ -s $O/d4d6/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS2/d4d6_s2${AXES#s2}.py --boot 500 --result_dir "$d" --out $O/d4d6/$n.json > $O/d4d6/$n.log 2>&1 || r=1
  [ -s $O/labels/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageK1/label_codon_agreement.py --result_dir "$d" --out $O/labels/$n.json > $O/labels/$n.log 2>&1 || r=1
  [ -s $O/slot/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS1/slot_structure.py --out $O/slot/$n.json "$d" > $O/slot/$n.log 2>&1 || r=1
  if [ $ds = coco ]; then [ -s $O/d7c/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS0/d7c_router_mass.py --targets $TD/stageS0/d7_targets.npz --out $O/d7c/$n.json "$d" > $O/d7c/$n.log 2>&1 || r=1; fi
  if [ $rt = off ]; then :
  elif [ $rt = student ]; then [ -s $O/mask_diag/$n.json ] || { timeout 1800 nice -n 10 $ENVR $PY $S/mask_diag.py "$d" 500 2> $O/mask_diag/$n.log | tail -1 > $O/mask_diag/$n.json || r=1; }
  else [ -s $O/mideval/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $S/offline_mideval.py --result_dir "$d" --out $O/mideval/$n.json > $O/mideval/$n.log 2>&1 || r=1; fi
  [ $r -eq 0 ] || echo "scoring failed: $n"; return $r; }
export -f score_one name; export O P TD S PY ENVR C CAP AXES SLOT2 EXTRA
rm -f $O/lists/dpart_*; split -n r/12 -d $O/lists/dirs.txt $O/lists/dpart_
np=$(ls $O/lists/dpart_* | wc -l); echo "scoring parts: $np"
pids=(); for p in $O/lists/dpart_*; do ( r=0; while read -r ds d rt; do score_one $ds "$d" $rt || r=1; done < $p; exit $r ) & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
ng=$(awk '$3 != "perm"' $O/lists/dirs.txt | wc -l); gs=$(ls $O/gstrat/*.json 2>/dev/null | wc -l); echo "scored gstrat $gs of $ng directories"; [ "$gs" -eq "$ng" ] || rc=1
npm=$(awk '$3 == "perm"' $O/lists/dirs.txt | wc -l); echo "permuted checkpoints with a matrix: $(ls $O/matrix/*P_*.json 2>/dev/null | wc -l) of $npm"
# final checkpoints: matrix for the unpermuted runs, decoding and label nMI for K64apG0 + OFF
: > $O/lists/finals.txt
while read -r ds arm seed rd; do
  N=$(echo "$arm" | sed -E 's/.*_N([0-9]+)$/\1/'); e=$(printf "%s/epoch_ckpt/e%03d" "$rd" "$N"); [ -d "$e" ] || { echo "missing final checkpoint $e"; rc=1; continue; }
  echo "$ds $arm $seed $e" >> $O/lists/finals.txt
done < $O/lists/runs.txt
if [ $DS = coco ]; then   # N39 is read against the OFF N44 run's e039 (as in addendum L)
  awk '$2 == "S2cK64G0OFF_N44"' $O/lists/runs.txt | while read -r ds arm seed rd; do echo "$ds ${arm}@e039 $seed $rd/epoch_ckpt/e039" >> $O/lists/finals.txt; done
fi
echo "final checkpoints: $(wc -l < $O/lists/finals.txt)"
while read -r ds arm seed e; do n=$(name "$e")
  [ -s $O/matrix/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/slot_axis_matrix.py --slot2 $SLOT2 --boot 200 --oracle_mix 0.0 1.0 $CAP $EXTRA --result_dir "$e" --out $O/matrix/$n.json > $O/matrix/$n.log 2>&1 || { echo "matrix failed: $n"; rc=1; }
  case $arm in *P_N*) continue;; esac
  [ -s $O/decoding/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field $FIELD --result_dir "$e" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || { echo "decoding failed: $n"; rc=1; }
done < $O/lists/finals.txt
nf=$(wc -l < $O/lists/finals.txt); nm=$(ls $O/matrix/*.json | wc -l); echo "matrix files $nm (finals $nf + permuted checkpoints $npm, overlaps counted once)"
nd=$(grep -vc "P_N" $O/lists/finals.txt); ndec=$(ls $O/decoding/*.json 2>/dev/null | wc -l); echo "decoded $ndec of $nd"; [ "$ndec" -eq "$nd" ] || rc=1
grep -v "P_N" $O/lists/finals.txt | awk '{print $4}' > $O/lists/labelnmi_dirs.txt
[ -s $O/labelnmi/labelnmi.json ] || timeout 7200 nice -n 10 $ENVR $PY $S/diag6/label_code_nmi.py --dataset $DS --runs $(cat $O/lists/labelnmi_dirs.txt) --out $O/labelnmi/labelnmi.json > $O/labelnmi/labelnmi.log 2>&1 || { echo "label nMI failed"; rc=1; }
$PY $S/summarize_pd_p.py --dataset $DS > $S/summarize_pd_p_$DS.log 2>&1 || rc=1
for x in gstrat d4d6 labels slot d7c mask_diag mideval matrix decoding labelnmi lists; do mkdir -p $B/p_$DS/$x; cp $O/$x/*.json $O/$x/*.txt $B/p_$DS/$x/ 2>/dev/null; done
cp $S/SUMMARY_P_${DS^^}.md $S/summary_pd_p_$DS.json $S/summarize_pd_p_$DS.log $S/*.py $S/*.sh $S/PREREGISTRATION.md $B/ 2>/dev/null; cp $S/diag6/*.py $B/diag6/ 2>/dev/null
( sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt > $S/source_digest_recheck_p_$DS.txt 2>&1 ); d=$?
echo "source digests unchanged since the amendment-8 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $S/source_digest_recheck_p_$DS.txt
[ $d -eq 0 ] || rc=1; cp $S/source_digest_recheck_p_$DS.txt $B/
echo "post_pd_p $DS rc=$rc $(date '+%F %T')"; exit "$rc"
