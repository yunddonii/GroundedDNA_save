#!/usr/bin/env bash
# TCX runner (2026-11-28; user order: proposal v2.1 priority 1 + the longer-length check). Training only; D-a and SR scoring are a
# separate, later package built from the produced files. Cell launch copied from stageSR/tcrt/run_tcrt.sh (stage V8 round-7 entry / route).
#   run_tcx.sh smoke "G1 G2"           two real smoke cells in parallel: tau (COCO TC s42, epochs 0-4) on G1, nest (Flickr base s42,
#                                      epochs 0-14) on G2 -> stageWD/fidelity_harness.py on the tau e004 (CPU) -> tau_evidence.py ->
#                                      nest_gate.py (nest smoke vs the 11-24 CPD Flickr s42 run, epochs 0..9) -> check_tcx.py smoke
#                                      -> out/smoke/smoke_ok.json
#   run_tcx.sh cells "G0 .. G5"        six distinct real GPU indices + smoke_gate_tcx.py -> six queues in parallel, queue i = one (arm, seed)
#                                      on GPU i, cells COCO -> NUS -> Flickr in that order (a queue stops at its first failed cell), guard
#                                      from the smoke -> check_tcx.py cells -> nest_gate.py for the three base s42 runs vs the 11-24 CPD
#                                      s42 runs up to the primary endpoint -> out/cells/cells_ok.json
# v3 (2026-11-28, after the smoke): cells mode also verifies the smoke evidence manifest (smoke_evidence.py) after the smoke gate;
# smoke mode unchanged from v1 (35a494b3, kept as run_tcx_v1_35a494b3.sh.txt).
# Runs once per mode (out/<mode> must be absent); no retry; exits with the first failing status.
# rc: 2 usage, 3 pins, 4 output exists / run dir exists, 5 construction check, 6 disk, 7 GPU busy or query failed, 8 no smoke_ok / smoke
#     gate failed, 10 cell(s) failed, 11 run checks failed, 12 pins changed during the run, 13 harness failed, 14 tau evidence failed,
#     15 nest gate failed (training finished; the TC arm must not be read)
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
WD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD
TAU=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt/tau_evidence.py
ST=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux
SUF=+bs+64+e+60+proj_lr+0.001
EVID_SHA=ab3b6fee93f2fc58ba0cd2efa099226693b40c8aec057f33a684488d9360c8c5   # out/smoke_evidence_manifest.json, built 2026-11-28 after the smoke
MODE=${1:-}; ARG=${2:-}
case $MODE in smoke|cells) ;; *) echo "usage: run_tcx.sh smoke \"G1 G2\" | cells \"G0 G1 G2 G3 G4 G5\""; exit 2;; esac
OUT=$T/out/$MODE
pins() { ( cd $T && sha256sum -c --quiet PINS_TCX.txt ) || { echo "[tcx] pins broken"; return 1; }; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 20000 ] || { echo "[tcx] /home free $fm MiB < 20000"; return 1; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[tcx] GPU query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[tcx] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[tcx] GPU $g busy"; return 1; }; done; return 0; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[tcx] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[tcx] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[tcx] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[tcx] a run dir for $t exists"; return 1; }; done; }
onedir() { local m; mapfile -t m < <(ls -d $R/*_$1$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[tcx] run dir for $1: ${#m[@]}" >&2; return 1; }; echo "${m[0]}"; }
# cell <gpu> <tag> <timeout s> <log dir>
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $T/cmds/$t.cmd) || return 1
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $ld/cells.txt; echo "[tcx] $t rc=$rc $(date '+%F %T')"; return "$rc"; }
gtag() { $PY -I -c "import sys; sys.path.insert(0, '$T'); import gen_tcx as G; $1"; }

[ ! -e $OUT ] || { echo "[tcx] $OUT exists; each mode runs once"; exit 4; }
pins || exit 3
$PY -I $T/gen_tcx.py --check > /dev/null || { echo "[tcx] construction check failed"; exit 5; }
floor || exit 6
read -ra G <<< "$ARG"
if [ $MODE = smoke ]; then
  [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
  gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
  TT=$(gtag "print(G.smoke_tags()['tau'])") && NT=$(gtag "print(G.smoke_tags()['nest'])") || exit 5
  REFF=$(gtag "import check_tcx as C; print(C.REF_RUN['flickr'])") || exit 5
  [ -d "$REFF" ] || { echo "[tcx] no reference run $REFF"; exit 5; }
  nodir $TT $NT || exit 4
  gpufree "${G[@]}" || exit 7
  mkdir -p $OUT || exit 4
  cp $T/PINS_TCX.txt $OUT/PINS_at_smoke.txt && sha256sum $OUT/PINS_at_smoke.txt | cut -d' ' -f1 > $OUT/PINS_at_smoke.sha256 || exit 4
  echo "[tcx] smoke tau $TT on GPU ${G[0]}, nest $NT on GPU ${G[1]}, start $(date '+%F %T %Z')"
  ( echo "start_tau $(date +%s)"; cell ${G[0]} $TT 3600 $OUT; r=$?; echo "end_tau $(date +%s)"; exit $r ) > $OUT/times_tau.txt & p1=$!
  ( echo "start_nest $(date +%s)"; cell ${G[1]} $NT 3600 $OUT; r=$?; echo "end_nest $(date +%s)"; exit $r ) > $OUT/times_nest.txt & p2=$!
  wait $p1; c1=$?; wait $p2; c2=$?
  grep -h -E '^(start|end)_' $OUT/times_tau.txt $OUT/times_nest.txt > $OUT/times.txt; grep -h '^\[tcx\]' $OUT/times_tau.txt $OUT/times_nest.txt
  [ $c1 -eq 0 ] && [ $c2 -eq 0 ] || { echo "[tcx] smoke cell rc tau=$c1 nest=$c2"; exit 10; }
  RT=$(onedir $TT) && RN=$(onedir $NT) || exit 11
  echo "[tcx] harness $(date '+%F %T')"
  ( cd $WD && timeout --kill-after=60 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0 \
      $PY $WD/fidelity_harness.py --cmd_file $T/cmds/$TT.cmd --ckpt_dir "$RT/epoch_ckpt/e004" --epoch 4 --out $OUT/harness_e004.pt ) > $OUT/harness.log 2>&1 \
    || { echo "[tcx] harness failed (log $OUT/harness.log)"; exit 13; }
  $PY -I $TAU $OUT/harness_e004.pt $OUT/tau_evidence.json > $OUT/tau_evidence.log 2>&1 || { echo "[tcx] tau evidence failed"; exit 14; }
  $PY -I $T/nest_gate.py --new "$RN" --ref "$REFF" --upto 9 --out $OUT/nest_smoke.json > $OUT/nest_smoke.log 2>&1 || { echo "[tcx] nest smoke failed"; exit 15; }
  $PY -I $T/check_tcx.py smoke $OUT || { echo "[tcx] smoke checks failed"; exit 11; }
  pins || exit 12
  echo "[tcx] smoke ok $(date '+%F %T %Z')"; exit 0
fi
[ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
SO=$T/out/smoke/smoke_ok.json; [ -s $SO ] || { echo "[tcx] no $SO: run the smoke first"; exit 8; }
mkdir -p $T/out/gates || exit 4
$PY -I $T/smoke_gate_tcx.py --tcx $T --status $ST/tcx_smoke_20261128.status --tmuxlog $ST/tcx_smoke_20261128.log \
  --out $T/out/gates/cells_gate_$(date +%Y%m%d_%H%M%S).json || { echo "[tcx] smoke gate failed; zero cells started"; exit 8; }
# (v3, supervision 'TCX v2 기술 검토' item 2) the canonical smoke record must be the same bytes as the evidence manifest built at its end
$PY -I $T/smoke_evidence.py verify $T/out/smoke_evidence_manifest.json --sha $EVID_SHA || { echo "[tcx] smoke evidence changed; zero cells started"; exit 8; }
GUARD=$($PY -I -c "import json,sys; g=json.load(open(sys.argv[1]))['guard_s']; assert isinstance(g, int) and 7200 <= g <= 43200; print(g)" $SO) || { echo "[tcx] bad guard"; exit 8; }
mapfile -t ALL < <(gtag "[print(G.tag(d, a, s)) for d in G.DATASETS for s in G.SEEDS for a in G.ARMS]") || exit 5
[ ${#ALL[@]} -eq 18 ] || { echo "[tcx] expected 18 tags, got ${#ALL[@]}"; exit 5; }
nodir "${ALL[@]}" || exit 4
gpufree "${G[@]}" || exit 7
mkdir -p $OUT || exit 4
echo "[tcx] cells start $(date '+%F %T %Z'); guard $GUARD s per cell; GPUs ${G[*]}"
queue() { local g=$1 a=$2 s=$3 ds t; for ds in coco nus flickr; do t=$(gtag "print(G.tag('$ds', '$a', $s))") || return 5
    cell $g $t $GUARD $OUT || return 1; done; return 0; }
pids=(); i=0
for s in 42 43 44; do for a in XB XT; do queue ${G[$i]} $a $s & pids+=($!); i=$((i + 1)); done; done
crc=0; for p in "${pids[@]}"; do wait $p || crc=1; done
[ $crc -eq 0 ] || { echo "[tcx] at least one cell failed: $(tr '\n' ' ' < $OUT/cells.txt)"; exit 10; }
$PY -I $T/check_tcx.py cells $OUT || { echo "[tcx] cell checks failed"; exit 11; }
nrc=0
for ds in coco nus flickr; do
  NB=$(onedir $(gtag "print(G.tag('$ds', 'XB', 42))")) || exit 11
  REF=$(gtag "import check_tcx as C; print(C.REF_RUN['$ds'])") && P=$(gtag "print(G.PRIMARY['$ds'])") || exit 5
  $PY -I $T/nest_gate.py --new "$NB" --ref "$REF" --upto $P --out $OUT/nest_$ds.json > $OUT/nest_$ds.log 2>&1 || { echo "[tcx] nest gate $ds FAILED"; nrc=15; }
done
pins || exit 12
[ $nrc -eq 0 ] || { echo "[tcx] cells trained but a nest gate failed: the TC arm is not read"; exit 15; }
echo "[tcx] cells ok $(date '+%F %T %Z')"; exit 0
