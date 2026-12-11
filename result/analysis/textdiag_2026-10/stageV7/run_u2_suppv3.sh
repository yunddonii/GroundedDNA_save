#!/usr/bin/env bash
# Stage V7 U2 v3 (U2S) semantic supplement, armwise (2026-11-14; PREREGISTRATION_U2_SUPP.md + correction, PREREGISTRATION_U2_V3.md section 3).
# New file for the v3 namespace; run_u2_supp.sh (v2) is unchanged. Same scorers, arguments and metric definitions; only the namespace
# (route u2v3, out_v3, tags with v3, status v7u2v3_all) and the arm list (the arms ADMITTED by the v3 usage gate) differ. CPU only; one pass.
#   run_u2_suppv3.sh smoke <outdir>   near_supp on CURRENT COCO s42 and dec_supp on CURRENT Flickr s42 into <outdir> (positive controls against stored readings)
#   run_u2_suppv3.sh record-smoke <outdir> <log> <status>   persist a finished smoke -> out_supp_smoke_v3/smoke_record.json (scorer + model hashes)
#   run_u2_suppv3.sh preflight        fail-closed: main chain status rc=0; a valid armwise out_v3/gates_ok.json; G1 + both smokes + the three cells of every
#                                     ADMITTED arm rc 0 in cells.txt and no cell of a non-admitted arm; a complete v3 main summary whose admitted list equals
#                                     the gate's; a passed smoke record whose hashes equal the current files. A main screen FAIL is not a process failure.
#   run_u2_suppv3.sh full             pins -> preflight -> near_supp + dec_supp for CURRENT 42-44 x 3 datasets and each admitted arm s42 -> summarize_u2_suppv3.py
# Env overrides (fixtures only): U2SUPP_STATUS, U2SUPP_OV, U2SUPP_SMOKE_RECORD.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stageV7
RR=/data/yschoi/gdna_fixedh_route/u2v3/result; OV=${U2SUPP_OV:-$O/out_v3}
STATUS=${U2SUPP_STATUS:-/data/yschoi/gdna_p3exec_authority/runs/v7u2v3_all.status}; SREC=${U2SUPP_SMOKE_RECORD:-$O/out_supp_smoke_v3/smoke_record.json}
SCORERS="$O/near_supp.py $O/dec_supp.py $O/u2_supp_lib.py $TD/precheck/global_stratified.py $TD/a3_v2.py $TD/stageS2/a3_v2_v6c.py $TD/stageS2/a3_v2_v6o.py $TD/stageRA/slot_aware_projection.py $TD/stageRA/postbio_score.py $TD/stagePD/codon_word_decoding.py /home/yschoi/gdna_textdiag/scripts/heldout_codon_decoding.py /home/yschoi/gdna_textdiag/model_siglip2.py"
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
tagof() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s$3;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s$3;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s$3;; esac; }
ep() { case $1 in coco) echo e044;; *) echo e009;; esac; }
grp() { case $1 in coco) echo coco_T10W15;; nus) echo nus_base;; flickr25k) echo flickr25k_base;; esac; }
rdir() { local M; mapfile -t M < <(ls -d $RR/*_$1+bs+64+e+60+proj_lr+0.001 $R/*_$1+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "rdir $1: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}"; }
cfg() { case $1 in coco) REF=$C/mscoco_clip_tokens_s1_v6c1f; CAPF=captions_axes_v6r3a.jsonl; AXES=v6o; FIELD=C_other_object; EXTRA="";;
  nus) REF=$C/nuswide_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="";;
  flickr25k) REF=$C/flickr25k_clip_tokens_s1_v6f; CAPF=captions_axes_v6r1.jsonl; AXES=v6c; FIELD=C_condition; EXTRA="--extra_rows_from_caption_file";; esac; }
# supp <ds> <kind: near_supp | dec_supp> <arm> <seed> <outroot>   (same scorer arguments as run_u2v3.sh score())
supp() { local ds=$1 k=$2 arm=$3 s=$4 root=$5 n d o a; n=$(grp $ds)_s$s; a=${arm}v3; [ "$arm" = CURRENT ] && a=""
  d=$(rdir $(tagof $ds "$a" $s)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$root/$arm/$k; mkdir -p $o
  [ -d "$d" ] || { echo "no checkpoint dir $d"; return 1; }; [ -s $o/$n.json ] && { echo "refusing to reuse $o/$n.json"; return 1; }
  case $k in
    near_supp) mkdir -p $o/gstrat; timeout 3600 nice -n 10 $ENVR $PY $O/near_supp.py --dist_out $o/$n.json -- --axes $AXES --boot 200 --oracle_mix 0.0 1.0 --caption_file $REF/$CAPF --reference_text_cache $REF $EXTRA --result_dir $d --out $o/gstrat/$n.json > $o/$n.log 2>&1;;
    dec_supp) timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY $O/dec_supp.py --supp_out $o/$n.json -- --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.scorer.json" > $o/$n.log 2>&1;;
  esac; }
export -f tagof ep grp rdir cfg supp; export PY R RR C O OV ENVR TD
adm_of() { env -u PYTHONPATH $PY - "$OV" <<'EOF'
import importlib.machinery, importlib.util, os, sys
V7 = '/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV7'
ld = importlib.machinery.SourceFileLoader('S3', os.path.join(V7, 'summarize_u2v3.py')); S = importlib.util.module_from_spec(importlib.util.spec_from_loader('S3', ld)); ld.exec_module(S)
S.B.OUT = sys.argv[1]; adm = S.admitted()
if not adm:
    sys.exit(1)
print(' '.join(adm))
EOF
}
preflight() {
  [ -s "$STATUS" ] || { echo "preflight FAIL: main chain status $STATUS missing (running, killed or not started)"; return 1; }
  grep -qx 'rc=0' "$STATUS" || { echo "preflight FAIL: main chain status is not rc=0 ($(head -1 "$STATUS"))"; return 1; }
  env -u PYTHONPATH $PY - "$OV" "$SREC" $SCORERS <<'EOF'
import hashlib, importlib.machinery, importlib.util, json, os, sys
ov, rec_p, scorers = sys.argv[1], sys.argv[2], sys.argv[3:]
V7 = '/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV7'
ld = importlib.machinery.SourceFileLoader('S3', os.path.join(V7, 'summarize_u2v3.py')); S = importlib.util.module_from_spec(importlib.util.spec_from_loader('S3', ld)); ld.exec_module(S)
B = S.B; B.OUT = ov; B.U2O = os.path.join(ov, 'u2')
def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        sys.exit(f'preflight FAIL: cannot read {p}: {e}')
load(os.path.join(ov, 'gates_ok.json'))
adm = S.admitted()
if not adm:
    sys.exit('preflight FAIL: gates_ok.json is not a valid armwise v3 gate with an admitted arm')
want = [B.G1T] + list(B.SMK.values()) + [B.tag(gr, a, 42) for gr in S.GROUPS for a in adm]
never = [B.tag(gr, a, 42) for gr in S.GROUPS for a in S.ARMS if a not in adm]
rc = {}
p = os.path.join(ov, 'u2', 'cells.txt')
if os.path.isfile(p):
    for l in open(p):
        r, t = l.strip().split('|'); rc[t] = int(r)
bad = [t for t in want if rc.get(t) != 0]
if bad:
    sys.exit(f'preflight FAIL: main runs without rc 0 in cells.txt: {bad}')
extra = [t for t in never if t in rc]
if extra:
    sys.exit(f'preflight FAIL: a cell of an arm that was not admitted is in cells.txt: {extra}')
sm = load(os.path.join(ov, 'summary_u2.json'))
if not all(k in sm for k in ('positive_controls', 'groups', 'verdict', 'candidate', 'admitted')) or sm.get('version') != 'v3' or not sm['positive_controls'] or not all(sm['positive_controls'].values()):
    sys.exit('preflight FAIL: main summary incomplete, not v3, or a positive control failed')
if sm['admitted'] != adm:
    sys.exit(f'preflight FAIL: main summary admitted list {sm["admitted"]} differs from the gate {adm}')
md = os.path.join(ov, 'SUMMARY_U2.md')
if not os.path.isfile(md) or 'INCOMPLETE' in open(md).read():
    sys.exit('preflight FAIL: SUMMARY_U2.md missing or INCOMPLETE')
rec = load(rec_p)
if rec.get('result') != 'pass':
    sys.exit('preflight FAIL: smoke record is not a pass')
cur = {os.path.realpath(f): hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in scorers}
mism = [f for f, h in cur.items() if rec.get('scorer_sha256', {}).get(f) != h]
if mism or set(rec.get('scorer_sha256', {})) != set(cur):
    sys.exit(f'preflight FAIL: smoke record scorer hashes differ from the current files: {mism or "file set differs"}')
print(f'preflight PASS: main chain rc 0, armwise gate valid (admitted {adm}), {len(want)} main runs rc 0, no cell of a non-admitted arm, main summary complete, smoke record pass with matching hashes')
EOF
}
case ${1:-} in
smoke)
  root=${2:?outdir}; mkdir -p $root
  ( supp coco near_supp CURRENT 42 $root ) & p1=$!; ( supp flickr25k dec_supp CURRENT 42 $root ) & p2=$!
  wait $p1; r1=$?; wait $p2; r2=$?; echo "smoke near_supp rc=$r1 dec_supp rc=$r2"
  $PY - "$root" <<'EOF'
import json, sys
root = sys.argv[1]; TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
a = json.load(open(f"{root}/CURRENT/near_supp/coco_T10W15_s42.json")); b = json.load(open(f"{TD}/stageRA/rcd/out/curnear/coco_T10W15_s42.json"))
same = all(a["per_axis"][ax]["all_pairs"][k] == b["per_axis"][ax]["all_pairs"][k] for ax in b["per_axis"] for k in ("pairs", "share_pairs"))
same &= all(a["per_axis"][ax]["all_pairs"]["by_distance"][d]["n"] == b["per_axis"][ax]["all_pairs"]["by_distance"][d]["n"] and
            a["per_axis"][ax]["all_pairs"]["by_distance"][d]["share"] == b["per_axis"][ax]["all_pairs"]["by_distance"][d]["share"] for ax in b["per_axis"] for d in b["per_axis"][ax]["all_pairs"]["by_distance"])
print("[near_supp] all_pairs = stored curnear:", same, {ax: v for ax, v in a["supplement_S1"]["per_axis"].items()})
x = json.load(open(f"{root}/CURRENT/dec_supp/flickr25k_base_s42.scorer.json")); y = json.load(open(f"{TD}/stageV6/fixed_sgp_lr05/out/hs0/B0/decoding/flickr25k_base_s42.json"))
same2 = all(abs(x[l][k][i][j] - y[l][k][i][j]) <= 1e-9 for l in ("codon", "codeword") for k in ("D_slot_by_axis", "coverage") for i in range(4) for j in range(4))
s = json.load(open(f"{root}/CURRENT/dec_supp/flickr25k_base_s42.json"))
print("[dec_supp] scorer output = stored hash-0 decoding:", same2, "calls", s["decode_calls"], [a["by_theta"]["0.5"] for a in s["per_axis"]])
sys.exit(0 if same and same2 else 1)
EOF
  rc=$?; [ $r1 -eq 0 ] && [ $r2 -eq 0 ] && [ $rc -eq 0 ]; rc=$?; echo "run_u2_suppv3 smoke rc=$rc"; exit $rc;;
preflight) preflight; exit $?;;
record-smoke)
  root=${2:?outdir}; log=${3:?log}; st=${4:?status}; mkdir -p $O/out_supp_smoke_v3
  [ -e $O/out_supp_smoke_v3/smoke_record.json ] && { echo "refusing to overwrite the smoke record"; exit 1; }
  $PY - "$root" "$log" "$st" "$O/out_supp_smoke_v3" $SCORERS <<'EOF'
import hashlib, json, os, shutil, sys, datetime
root, log, st, dst, scorers = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
L = open(log).read(); S = open(st).read().split()
start = [l for l in L.splitlines() if l.startswith('TMUX_RUN_START=')][0].split('=', 1)[1].split('  ')[0]
t0 = datetime.datetime.strptime(start, '%Y-%m-%d %H:%M:%S').timestamp()
checks = {'status rc=0': 'rc=0' in S, 'near_supp all_pairs = stored curnear': '[near_supp] all_pairs = stored curnear: True' in L,
          'dec_supp scorer = stored hash-0 decoding': '[dec_supp] scorer output = stored hash-0 decoding: True' in L,
          'smoke rc=0 line': 'run_u2_suppv3 smoke rc=0' in L,
          'every scorer file predates the smoke start': all(os.path.getmtime(f) < t0 for f in scorers)}
outs = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        src = os.path.join(dp, f); rel = os.path.relpath(src, root); os.makedirs(os.path.join(dst, os.path.dirname(rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(dst, rel)); outs[rel] = hashlib.sha256(open(src, 'rb').read()).hexdigest()
shutil.copy2(log, os.path.join(dst, 'smoke.log')); shutil.copy2(st, os.path.join(dst, 'smoke.status'))
rec = {'result': 'pass' if all(checks.values()) else 'fail', 'checks': checks, 'smoke_start': start, 'log': log, 'log_sha256': hashlib.sha256(L.encode()).hexdigest(),
       'outputs_sha256': outs, 'scorer_sha256': {os.path.realpath(f): hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in scorers},
       'note': 'record of an already finished smoke (not rerun); scorer files unchanged since before the smoke start'}
json.dump(rec, open(os.path.join(dst, 'smoke_record.json'), 'w'), indent=1); print(rec['result'], checks)
sys.exit(0 if rec['result'] == 'pass' else 1)
EOF
  exit $?;;
full)
  ( cd $O && sha256sum -c --quiet PINS_U2_SUPP_v3.txt ) || { echo "supp pins broken"; exit 1; }
  preflight || { echo "run_u2_suppv3 full: preflight failed; no scorer launched"; exit 1; }
  ADM=$(adm_of) || { echo "run_u2_suppv3 full: no admitted arm; no scorer launched"; exit 1; }; read -ra ARMS_ADM <<< "$ADM"
  [ ! -e $OV/u2/jobs_supp.txt ] || { echo "run_u2_suppv3 full: an earlier supplement job list exists; no scorer launched"; exit 1; }
  J=$OV/u2/jobs_supp.txt; : > $J
  for s in 42 43 44; do for ds in coco nus flickr25k; do for k in near_supp dec_supp; do echo "$ds $k CURRENT $s $OV" >> $J; done; done; done
  for arm in "${ARMS_ADM[@]}"; do for ds in coco nus flickr25k; do for k in near_supp dec_supp; do echo "$ds $k $arm 42 $OV" >> $J; done; done; done
  xargs -P 8 -L 1 bash -c 'supp "$0" "$1" "$2" "$3" "$4"' < $J > $OV/u2/supp_scoring.log 2>&1; rc=$?
  n=$(ls $OV/*/near_supp/*.json $OV/*/dec_supp/*_s4?.json 2>/dev/null | grep -vc scorer); want=$(( 18 + 6 * ${#ARMS_ADM[@]} )); echo "supp outputs: $n of $want (admitted arms: ${ARMS_ADM[*]})"; [ "$n" -eq "$want" ] || rc=1
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_u2_suppv3.py || rc=1; fi
  echo "run_u2_suppv3 full rc=$rc $(date '+%F %T')"; exit $rc;;
*) echo "usage: run_u2_suppv3.sh smoke <outdir> | preflight | record-smoke <outdir> <log> <status> | full"; exit 2;;
esac
