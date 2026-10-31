# Addendum LR2 scoring (2026-10-27): `post_vlr2.sh nus|flickr25k` = post_vlr.sh for the horizon-20 arm (V6fK64apG0PSL2_N9), queues vlr2_q*,
# reducer summarize_lr2.py, pin amend15. Original header of post_vlr.sh:
# Addendum LR1 scoring (2026-10-26): `post_vlr.sh nus|flickr25k|coco` = post_vy.sh for the aligned-LR-horizon arm (V6fK64apG0PSL_N9 /
# V6c1fK64apG0PSL_N44), no codebook-mean siblings, reducer summarize_lr.py. Original header of post_vy.sh:
# Addendum Y scoring (2026-10-22): `post_vy.sh nus|flickr25k` = post_vf.sh for the D1 + D2 arm only (no permutation, no OFF: summarize_lr.py reads
# the base and OFF scores from stageV6/v6f_<ds>/). Original header of post_vf.sh:
# Addendum W scoring (2026-10-22): `post_vf.sh nus|flickr25k` = post_v6.sh on the filled v6f caches (arms V6fK64apG0PS + permutation
# V6fK64apG0PSP, reused OFF re-scored against the v6f captions). Original header of post_v6.sh:
# axes_v6 scoring (addendum T, 2026-10-22): `post_v6.sh nus|flickr25k`. Copy of stagePD/post_pd_p.sh with the v6 modes: reference = the v6 cache,
#  gstrat --axes v6c, matrix --slot2 v6c, d4d6_v6c, decoding --slot3_field C_action; runs from the v6 bundle (new cells) and the PD bundle
#  (reused matched OFF); output stageV6/v6_<ds>/; reducer summarize_v6.py.
set -u
DS=${1:?nus|flickr25k}
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; O=$V/vlr2_$DS; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
case $DS in
  nus)  RDS=nuswide; SUF=v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; SLOT2=v6c; FIELD=C_condition
        NEWARMS="V6fK64apG0PSL2_N9"; PARM="NO_PERMUTED_ARM"; OFFARMS=""; NEXP=3;;
  flickr25k) RDS=flickr25k; SUF=v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; SLOT2=v6c; FIELD=C_condition
        NEWARMS="V6fK64apG0PSL2_N9"; PARM="NO_PERMUTED_ARM"; OFFARMS=""; NEXP=3;;
  coco) echo "addendum LR2 is NUS / Flickr only"; exit 2;;
  *) echo "unknown dataset $DS"; exit 2;;
esac
REF=$C/${RDS}_clip_tokens_s1_$SUF; CAP="--caption_file $REF/$CAPF --reference_text_cache $REF"
EXTRA=""; [ $DS = flickr25k ] && EXTRA="--extra_rows_from_caption_file"   # Flickr: 500 held-out + 1,500 captioned eval-DB rows, as in addendum L
[ -s $REF/$CAPF ] && [ -s $REF/SLOT_MAP.json ] || { echo "reference cache missing: $REF"; exit 1; }
rc=0; t0=$(date +%s)
until [ -s $V/n_queues_vlr2.txt ]; do [ $(( $(date +%s) - t0 )) -gt 28800 ] && { echo "TIMEOUT waiting for the launcher"; exit 1; }; sleep 60; done
NQ=$(cat $V/n_queues_vlr2.txt)
for q in $(seq 0 $((NQ - 1))); do
  until grep -q '^rc=' "$RUNS/vlr2_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 86400 ] && { echo "TIMEOUT vlr2_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/vlr2_q$q.status" 2>/dev/null || { echo "vlr2_q$q rc != 0"; rc=1; }
done
mkdir -p $O/gstrat $O/d4d6 $O/labels $O/slot $O/d7c $O/mask_diag $O/mideval $O/lists $O/matrix $O/decoding $O/labelnmi
pat=$(echo "$NEWARMS $PARM $OFFARMS" | tr ' ' '|')
awk -v ds=$DS -v pat="^($pat)\$" '$1 == ds && $2 ~ pat && $3 ~ /^(42|43|44)$/ {print $1, $2, $3, $4}' $B/eval_runs.txt $BPD/eval_runs.txt | sort -u > $O/lists/runs.txt
echo "V6 $DS runs: $(wc -l < $O/lists/runs.txt) (expected $NEXP)"; [ "$(wc -l < $O/lists/runs.txt)" -eq $NEXP ] || { echo "run count mismatch"; rc=1; }
: > $O/lists/dirs.txt
while read -r ds arm seed rd; do
  for e in "$rd"/epoch_ckpt/e[0-9][0-9][0-9]; do
    [ -d "$e" ] || continue; cb="${e}_cb"
    if [ "$arm" = "$PARM" ]; then echo "$ds $e perm" >> $O/lists/dirs.txt; continue; fi
    if grep -qE '^disable_text_supervision-*True$' "$e/args.txt"; then echo "$ds $e off" >> $O/lists/dirs.txt; continue; fi
    echo "$ds $e student" >> $O/lists/dirs.txt          # (addendum LR1) no codebook-mean sibling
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
  [ $rt = off ] || [ -s $O/d4d6/$n.json ] || timeout 1800 nice -n 10 $ENVR $PY $TD/stageS2/d4d6_${AXES}.py --boot 500 --result_dir "$d" --out $O/d4d6/$n.json > $O/d4d6/$n.log 2>&1 || r=1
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
  [ -s $O/decoding/$n.json ] || timeout 2400 nice -n 10 $ENVR $PY $S/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$e" --caption_file $REF/$CAPF --out $O/decoding/$n.json > $O/decoding/$n.log 2>&1 || { echo "decoding failed: $n"; rc=1; }
done < $O/lists/finals.txt
nf=$(wc -l < $O/lists/finals.txt); nm=$(ls $O/matrix/*.json | wc -l); echo "matrix files $nm (finals $nf + permuted checkpoints $npm, overlaps counted once)"
nd=$(grep -vc "P_N" $O/lists/finals.txt); ndec=$(ls $O/decoding/*.json 2>/dev/null | wc -l); echo "decoded $ndec of $nd"; [ "$ndec" -eq "$nd" ] || rc=1
grep -v "P_N" $O/lists/finals.txt | awk '{print $4}' > $O/lists/labelnmi_dirs.txt
[ -s $O/labelnmi/labelnmi.json ] || timeout 7200 nice -n 10 $ENVR $PY $S/diag6/label_code_nmi.py --dataset $DS --runs $(cat $O/lists/labelnmi_dirs.txt) --out $O/labelnmi/labelnmi.json > $O/labelnmi/labelnmi.log 2>&1 || { echo "label nMI failed"; rc=1; }
$PY $V/summarize_lr2.py --dataset $DS > $V/summarize_lr2_$DS.log 2>&1 || rc=1
for x in gstrat d4d6 labels slot d7c mask_diag mideval matrix decoding labelnmi lists; do mkdir -p $B/vlr2_$DS/$x; cp $O/$x/*.json $O/$x/*.txt $B/vlr2_$DS/$x/ 2>/dev/null; done
cp $V/SUMMARY_LR2_*.md $V/summary_lr2_*.json $V/summarize_lr2_$DS.log $V/*.py $V/*.sh $V/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $V/SOURCE_DIGESTS_amend15.txt > $V/source_digest_recheck_lr2_$DS.txt 2>&1 ); d=$?
echo "trainer source digests unchanged since the amendment-15 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $V/source_digest_recheck_lr2_$DS.txt
[ $d -eq 0 ] || rc=1; cp $V/source_digest_recheck_lr2_$DS.txt $B/
echo "post_vlr2 $DS rc=$rc $(date '+%F %T')"; exit "$rc"
