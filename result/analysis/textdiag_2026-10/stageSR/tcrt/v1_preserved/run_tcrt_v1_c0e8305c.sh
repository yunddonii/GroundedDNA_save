#!/usr/bin/env bash
# TCRT runner (2026-11-26; user order "TC 설정을 다시 학습하고 채점해보자." + "TC + base 둘 다"). Training only; SR scoring is a separate,
# later package built from the produced files. Cell launch copied from stageV8/run_step.sh cell() (round-7 entry / route).
#   run_tcrt.sh smoke GPU            one real TC26 s42 cell, epochs 0-4 -> stageWD/fidelity_harness.py on its e004 (CPU)
#                                    -> tau_evidence.py -> check_tcrt.py smoke out/smoke -> out/smoke/smoke_ok.json
#   run_tcrt.sh cells "G1 .. G6"     refuses without smoke_ok.json -> 6 cells in parallel (B26 / TC26 x s42-44), guard from the smoke
#                                    -> check_tcrt.py cells out/cells -> out/cells/cells_ok.json
# Runs once per mode (out/<mode> must be absent); no retry; exits with the first failing status.
# rc: 2 usage, 3 pins, 4 output exists / run dir exists, 5 construction check, 6 disk, 7 GPU busy or query failed, 8 no smoke_ok,
#     10 cell(s) failed, 11 run checks failed, 12 pins changed during the run, 13 harness failed, 14 tau evidence failed
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
WD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD
MODE=${1:-}; ARG=${2:-}
case $MODE in smoke|cells) ;; *) echo "usage: run_tcrt.sh smoke GPU | cells \"G1 G2 G3 G4 G5 G6\""; exit 2;; esac
OUT=$T/out/$MODE
pins() { ( cd $T && sha256sum -c --quiet PINS_TCRT.txt ) || { echo "[tcrt] pins broken"; return 1; }; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 20000 ] || { echo "[tcrt] /home free $fm MiB < 20000"; return 1; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[tcrt] GPU query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[tcrt] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[tcrt] GPU $g busy"; return 1; }; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[tcrt] a run dir for $t exists"; return 1; }; done; }
# cell <gpu> <tag> <timeout s> <log dir>
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $T/cmds/$t.cmd) || return 1
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $ld/cells.txt; echo "[tcrt] $t rc=$rc $(date '+%F %T')"; return "$rc"; }

[ ! -e $OUT ] || { echo "[tcrt] $OUT exists; each mode runs once"; exit 4; }
pins || exit 3
$PY -I $T/gen_tcrt.py --check > /dev/null || { echo "[tcrt] construction check failed"; exit 5; }
floor || exit 6
if [ $MODE = smoke ]; then
  [[ "$ARG" =~ ^[0-5]$ ]] || { echo "give one GPU index"; exit 2; }
  TAG=$($PY -I -c "import sys; sys.path.insert(0, '$T'); import gen_tcrt as G; print(G.smoke_tag())") || exit 5
  nodir $TAG || exit 4
  gpufree $ARG || exit 7
  mkdir -p $OUT || exit 4
  echo "[tcrt] smoke $TAG on GPU $ARG start $(date '+%F %T %Z')"
  echo "start $(date +%s)" > $OUT/times.txt
  cell $ARG $TAG 3600 $OUT; crc=$?
  echo "end $(date +%s)" >> $OUT/times.txt
  [ $crc -eq 0 ] || { echo "[tcrt] smoke cell rc=$crc"; exit 10; }
  mapfile -t RD < <(ls -d $R/*_${TAG}+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#RD[@]} -eq 1 ] || { echo "[tcrt] smoke run dir: ${#RD[@]}"; exit 11; }
  # the REAL trainer's first training step on the smoke e004 checkpoint, CPU (stageWD/fidelity_harness.py, unchanged, pinned)
  echo "[tcrt] harness $(date '+%F %T')"
  ( cd $WD && timeout --kill-after=60 1800 env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0 \
      $PY $WD/fidelity_harness.py --cmd_file $T/cmds/$TAG.cmd --ckpt_dir "${RD[0]}/epoch_ckpt/e004" --epoch 4 --out $OUT/harness_e004.pt ) > $OUT/harness.log 2>&1 \
    || { echo "[tcrt] harness failed (log $OUT/harness.log)"; exit 13; }
  $PY -I $T/tau_evidence.py $OUT/harness_e004.pt $OUT/tau_evidence.json > $OUT/tau_evidence.log 2>&1 || { echo "[tcrt] tau evidence failed"; exit 14; }
  $PY -I $T/check_tcrt.py smoke $OUT || { echo "[tcrt] smoke checks failed"; exit 11; }
  pins || exit 12
  echo "[tcrt] smoke ok $(date '+%F %T %Z')"; exit 0
fi
read -ra G <<< "$ARG"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
SO=$T/out/smoke/smoke_ok.json; [ -s $SO ] || { echo "[tcrt] no $SO: run the smoke first"; exit 8; }
GUARD=$($PY -I -c "import json,sys; g=json.load(open(sys.argv[1]))['guard_s']; assert isinstance(g, int) and 7200 <= g <= 43200; print(g)" $SO) || { echo "[tcrt] bad guard"; exit 8; }
TAGS=(); for s in 42 43 44; do for a in B26 TC26; do TAGS+=(td1_coco_V6c1fK64apG0PS${a}_N44_s$s); done; done
nodir "${TAGS[@]}" || exit 4
gpufree "${G[@]}" || exit 7
mkdir -p $OUT || exit 4
echo "[tcrt] cells start $(date '+%F %T %Z'); guard $GUARD s; GPUs ${G[*]}"
pids=(); i=0
for t in "${TAGS[@]}"; do cell ${G[$i]} $t $GUARD $OUT & pids+=($!); i=$((i + 1)); done
crc=0; for p in "${pids[@]}"; do wait $p || crc=1; done
[ $crc -eq 0 ] || { echo "[tcrt] at least one cell failed: $(tr '\n' ' ' < $OUT/cells.txt)"; exit 10; }
$PY -I $T/check_tcrt.py cells $OUT || { echo "[tcrt] cell checks failed"; exit 11; }
pins || exit 12
echo "[tcrt] cells ok $(date '+%F %T %Z')"; exit 0
