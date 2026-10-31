# Addendum PDS scoring (2026-10-29): `post_vpdstc.sh coco` = post_vpdt.sh for V6c1fK64apG0PSPDTSTC N44 (queues vpdstc_q0..2), router_pdstc.sh
# Addendum PDSTC scoring (2026-10-29; copy of post_vpds.sh: arm V6c1fK64apG0PSPDTSTC N44, queues vpdstc_q0..2, router_pdstc.sh, Slot CLIPScore prefix pdstc, R2 probe, summarize_pdstc.py vs the base (kD) and vs PDS (c2w), then Deploy-time Sparse OT run_qot_pdstc.sh). Original header follows.
# (snapshot ra_20261029a), Slot CLIPScore under prefix pds, the Stage R2 probe on the three finals, summarize_pds.py (mechanism kD, axis
# rule (b), alongside PDT / D3 / anchor recipe), then Deploy-time Sparse OT on the finals (stageRA/run_qot_pds.sh). Pin amend19.
# Original header of post_vpdt.sh:
# Addendum PDT scoring (2026-10-28): `post_vpdt.sh coco` = post_vsntc.sh for V6c1fK64apG0PSPDT N44 (queues vpdt_q0..2), router_pdt.sh
# (snapshot ra_20261028c), Slot CLIPScore under prefix pdt, the Stage R2 probe on the three finals, then summarize_pdt.py (mechanism top1T,
# vs the base). Pin amend17. Original header of post_vsntc.sh:
# Addenda SN / TC scoring (2026-10-28): `post_vsntc.sh coco` = post_vtv.sh for V6c1fK64apG0PSNEG and V6c1fK64apG0PSTC N44 (queues vsntc_q0..5),
# router_sntc.sh (snapshot ra_20261028b), Slot CLIPScore under prefix sntc, the Stage R2 instance probe on the six finals, then summarize_sntc.py
# twice (NEG: mechanism tcos; TC: mechanism c2w; both vs the base). Pin amend16. Original header of post_vtv.sh:
# Addendum TV scoring (2026-10-28): `post_vtv.sh coco` = post_vdvtv.sh for V6c1fK64apG0PSTV N44 (queues vtv_q0..2), router_tv.sh,
# Slot CLIPScore under prefix tv, then summarize_tv.py (TV vs the base; DV-TV and DV alongside). Original header of post_vdvtv.sh:
# Addendum DV, arm DV-TV scoring (2026-10-28): `post_vdvtv.sh coco` = post_vdv.sh for V6c1fK64apG0PSDVTV N44 (queues vdvtv_q0..2), router_dvtv.sh,
# Slot CLIPScore under prefix dvtv, then summarize_dv.py for all three arms. Original header of post_vdv.sh:
# Addendum DV scoring (2026-10-28): `post_vdv.sh coco` = post_vaa2.sh for the dense-value arms V6c1fK64apG0PSDV (vs the base) and
# V6c1fK64apG0PSAe15DV (vs AA2-015), N44, queues vdv_q0..5 (two batches of 3), + router_dv.sh (snapshot ra_20261028) + summarize_dv.py.
# Original header of post_vaa2.sh:
# Addendum AA2 scoring (2026-10-26): `post_vaa2.sh coco` = post_vab.sh for V6c1fK64apG0PSAe15 / V6c1fK64apG0PSAe10 (frozen CLIP-space routing,
# CLIP-scale epsilon), + router_aa2.sh + summarize_aa2.py. Original header of post_vab.sh:
# Addenda AA / AB scoring (2026-10-25): `post_vab.sh coco` = post_vzc.sh for the grounded-routing arms V6c1fK64apG0PSA (AA) and V6c1fK64apG0PSG (AB),
# N44 only, no codebook-mean siblings (an AA checkpoint has no adapted-space anchors), + router_ab.sh (top1_diag / router_grounding / router_probe on
# arm and base finals, snapshot ra_20261025) + summarize_aa2.py. Original header of post_vzc.sh:
# Addendum Z-C scoring (2026-10-23): `post_vzc.sh coco` = post_c1f.sh for the D3 arm only (V6c1fK64apG0PSS N44 / N39; base + OFF scores are read
# from stageV6/v6c1f_coco/ by summarize_aa2.py) + the router readings (stageRA router_probe / router_grounding, modes T,D) on arm and base finals.
# Original header of post_c1f.sh:
# Addendum X scoring (2026-10-22): `post_c1f.sh coco` = post_vf.sh for COCO C1 on the filled v6c1f cache (N44, N39, permutation N44; OFF N44
# re-scored, N39 read against its e039). Original header of post_vf.sh:
# Addendum W scoring (2026-10-22): `post_vf.sh nus|flickr25k` = post_v6.sh on the filled v6f caches (arms V6fK64apG0PS + permutation
# V6fK64apG0PSP, reused OFF re-scored against the v6f captions). Original header of post_v6.sh:
# axes_v6 scoring (addendum T, 2026-10-22): `post_v6.sh nus|flickr25k`. Copy of stagePD/post_pd_p.sh with the v6 modes: reference = the v6 cache,
#  gstrat --axes v6c, matrix --slot2 v6c, d4d6_v6c, decoding --slot3_field C_action; runs from the v6 bundle (new cells) and the PD bundle
#  (reused matched OFF); output stageV6/v6_<ds>/; reducer summarize_v6.py.
set -u
DS=${1:?coco}
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; O=$V/vpdstc_$DS; P=$TD/precheck
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; BPD=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
RUNS=/data/yschoi/gdna_p3exec_authority/runs; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
ENVR="env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"; C=/home/yschoi/gdna_cache_dense
case $DS in
  coco) RDS=mscoco; SUF=v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; SLOT2=v6o; FIELD=C_other_object
        NEWARMS="V6c1fK64apG0PSPDTSTC_N44"; PARM="NO_PERMUTED_ARM"; OFFARMS=""; NQ=3; NEXP=3;;
  *) echo "unknown dataset $DS"; exit 2;;
esac
REF=$C/${RDS}_clip_tokens_s1_$SUF; CAP="--caption_file $REF/$CAPF --reference_text_cache $REF"
EXTRA=""; [ $DS = flickr25k ] && EXTRA="--extra_rows_from_caption_file"   # Flickr: 500 held-out + 1,500 captioned eval-DB rows, as in addendum L
[ -s $REF/$CAPF ] && [ -s $REF/SLOT_MAP.json ] || { echo "reference cache missing: $REF"; exit 1; }
rc=0; t0=$(date +%s)
until [ -s $V/n_queues_vpdstc.txt ]; do [ $(( $(date +%s) - t0 )) -gt 28800 ] && { echo "TIMEOUT waiting for the launcher"; exit 1; }; sleep 60; done
for q in $(seq 0 $((NQ - 1))); do
  until grep -q '^rc=' "$RUNS/vpdstc_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 86400 ] && { echo "TIMEOUT vpdstc_q$q"; rc=1; break; }; sleep 60; done
  grep -q '^rc=0' "$RUNS/vpdstc_q$q.status" 2>/dev/null || { echo "vpdstc_q$q rc != 0"; rc=1; }
done
# (PDS gate) every arm run's train losses must be finite at every epoch before anything is scored
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || { echo "PDSTC: a non-finite train loss"; exit 1; }
import csv, math, sys
B = sys.argv[1]; bad = []
runs = [l.split() for l in open(B + "/eval_runs.txt") if len(l.split()) == 4 and l.split()[0] == "coco" and l.split()[1] in ("V6c1fK64apG0PSPDTSTC_N44",)]
for ds, arm, seed, rd in runs:
    for r in csv.DictReader(open(rd + "/log.csv")):
        for k, v in r.items():
            if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v)):
                bad.append((arm, seed, r["epoch"], k))
print(f"PDSTC finiteness: {len(runs)} runs checked, non-finite {len(bad)} {bad[:3]}"); sys.exit(1 if (bad or len(runs) != 3) else 0)
PYEOF
# (disk) the three arm cells are finished: their best-checkpoint copies are not read by any scorer (finals and
# epoch checkpoints are); delete them now and record the list in the bundle.
for f in $(ls /home/yschoi/GroundedDNA/result/*_td1_coco_V6c1fK64apG0PSPDTSTC_N44_s4[234]+bs*/model_state_dict_best.pth 2>/dev/null); do
  echo "$f $(sha256sum "$f" | cut -c1-16)" >> $B/pruned_best_checkpoints_20261029_pdstc.txt; rm -f "$f"; done
echo "disk after pruning best copies: $(df -h --output=avail /home | tail -1)"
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
    echo "$ds $e student" >> $O/lists/dirs.txt          # (addenda AA / AB) no codebook-mean sibling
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
bash $V/router_pdstc.sh || rc=1
# (Stage R2 readings on the three finals; reported) dataset in the label so no two runs share an output name
R2B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageR2_instance_20261028
R2G=$(grep -m1 -o "gpu=[0-9]" $RUNS/vpdstc_q0.log | cut -d= -f2)   # (PDSTC) the probe runs on a training cell's GPU, never next to the COCO test encode's sparse-OT solver
while read -r ds arm seed rd; do
  [ -s $R2B/r2_coco_${arm}_s${seed}.json ] || CUDA_VISIBLE_DEVICES=$R2G GDNA_SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261029a timeout 900 env -u PYTHONPATH $PY $TD/stageR2/r2_instance_probe.py --run "$rd" --n 1000 --modes T,D --out $R2B/r2_coco_${arm}_s${seed}.json >> $R2B/probe_pdstc.log 2>&1 || rc=1
done < $O/lists/runs.txt
nr2=$(ls $R2B/r2_coco_V6c1fK64apG0PSPDTSTC_N44_s4[234].json 2>/dev/null | wc -l); echo "R2 probe: $nr2 of 3"; [ "$nr2" -eq 3 ] || rc=1
# (2026-10-28) Slot CLIPScore on the three arm finals (validated tool, MODI 2026-10-28; comparators' scores = out_scs/val_*), free GPUs, then a count.
RA=$PWD/$TD/stageRA; awk '$1 == "coco" && $2 ~ /^V6c1fK64apG0PSPDTSTC_N44$/ && $3 ~ /^(42|43|44)$/ {print $2, $3, $4}' $B/eval_runs.txt | sort -u > $RA/out_scs/pdstc_runs.txt
mapfile -t SG < <(for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done)
[ ${#SG[@]} -ge 1 ] || SG=("")
bash $RA/run_scs_queue.sh $RA/out_scs/pdstc_runs.txt "${SG[0]}" pdstc > $RA/out_scs/pdstc_queue.log 2>&1 || rc=1
nsc=$(ls $RA/out_scs/pdstc_*_N44_s4[234].json 2>/dev/null | wc -l); echo "Slot CLIPScore: $nsc of $(wc -l < $RA/out_scs/pdstc_runs.txt) arm runs"; [ "$nsc" -eq 3 ] || rc=1
$PY $V/summarize_pdstc.py --dataset $DS --arm V6c1fK64apG0PSPDTSTC --odir vpdstc --mech kD --out_tag pdstc > $V/summarize_pdstc_$DS.log 2>&1 || rc=1
$PY $V/summarize_pdstc.py --dataset $DS --arm V6c1fK64apG0PSPDTSTC --odir vpdstc --comp V6c1fK64apG0PSPDTS_N44 --cdir vpds --mech c2w --out_tag pdstc_vs_pds > $V/summarize_pdstc_vs_pds_$DS.log 2>&1 || rc=1
for x in gstrat d4d6 labels slot d7c mask_diag mideval matrix decoding labelnmi lists; do mkdir -p $B/vpdstc_$DS/$x; cp $O/$x/*.json $O/$x/*.txt $B/vpdstc_$DS/$x/ 2>/dev/null; done
cp $V/SUMMARY_PDSTC*_${DS^^}.md $V/summary_pdstc*_$DS.json $V/summarize_pdstc*_$DS.log $V/*.py $V/*.sh $V/PREREGISTRATION.md $B/ 2>/dev/null
( sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt > $V/source_digest_recheck_pdstc_$DS.txt 2>&1 ); d=$?
echo "trainer source digests unchanged since the amendment-19 pin: $([ $d -eq 0 ] && echo yes || echo NO)" | tee -a $V/source_digest_recheck_pdstc_$DS.txt
[ $d -eq 0 ] || rc=1; cp $V/source_digest_recheck_pdstc_$DS.txt $B/
# (reported) Deploy-time Sparse OT on the three PDS finals (addendum PDS; one process per GPU; own summary SUMMARY_CWM_PDS.md)
bash $PWD/$TD/stageRA/run_qot_pdstc.sh > $PWD/$TD/stageRA/qot_pdstc.log 2>&1 || { echo "Deploy-time Sparse OT scoring failed (see stageRA/qot_pdstc.log)"; rc=1; }
tail -3 $PWD/$TD/stageRA/qot_pdstc.log
echo "post_vpdstc $DS rc=$rc $(date '+%F %T')"; exit "$rc"
