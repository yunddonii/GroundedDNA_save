#!/usr/bin/env bash
# (2026-12-03) CPD + RO refit runner, seed 42 x COCO / NUS / Flickr, stop 59 (P = COCO e044 / NUS, Flickr e009 and L = e059 from one run).
# Derived from stageCPDT/run_cpdrf.sh (diff: run_rotrf.vs_run_cpdrf.diff). Training only: train split, val_split_ratio 0, selection_mode
# refit, no --eval, so no official code, metric, label or loader. Commands: stageROT/refit/cmds (gen_rotrf.py --check must pass).
#   run_rotrf.sh plan  "G0 G1 G2"   read-only preflight; launches nothing and creates nothing
#   run_rotrf.sh all   "G0 G1 G2"   preflight -> Flickr smoke (epochs 0-1, real launcher, own tag) on G0 -> PIN -> check_rotrf.py smoke
#                                   -> gate -> 3 cells in parallel (G0 COCO, G1 NUS, G2 Flickr) -> PIN -> check_rotrf.py cells
#   run_rotrf.sh cells "G0 G1 G2"   preflight -> gate -> cells -> PIN -> check (manual path, only after an `all` that stopped at the gate)
# preflight = construction check, PIN rehash + the 3 RO source shas, /home floor, GPU indices valid and distinct, no run dir, GPUs idle.
# gate = check_rotrf.py gate (smoke_ok.json must be a passing record bound to THIS command / source / PIN identity) + PIN + floor + no
# run dir + GPUs idle. Each mode runs once (out/<mode> must be absent); no retry; exits with the failing step's status.
# rc: 0 ok | 2 usage / bad GPU list | 4 output or run dir exists | 5 construction check | 6 disk | 7 GPU busy or query failed
#     | 8 gate refused / no smoke record | 9 PIN or source sha mismatch | 10 cell(s) failed (trainer rc, 124 = timeout, in out/<mode>/cells.txt)
#     | 11 checks failed
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/refit
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; WT=/home/yschoi/gdna_textdiag
R=/home/yschoi/GroundedDNA/result; WR=$WT/result
MODE=${1:-}; ARG=${2:-}
case $MODE in plan|all|cells) ;; *) echo "usage: run_rotrf.sh plan|all|cells \"G0 G1 G2\""; exit 2;; esac
read -ra G <<< "$ARG"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
SM=td1_flickr_V6fK64apG0PSCPDRORF_smoke1_s42
CC=td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42; CN=td1_nus_V6fK64apG0PSCPDRORF_N59_s42; CF=td1_flickr_V6fK64apG0PSCPDRORF_N59_s42
TMO_SM=1800; TMO_C=7200; TMO_N=7200; TMO_F=3600
SRC="config.py=9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4 model_siglip2.py=ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f train_siglip2.py=b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c"
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[rotrf] /home free $fm MiB < 22528"; return 1; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[rotrf] GPU query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[rotrf] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[rotrf] GPU $g busy"; return 1; }; done; return 0; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[rotrf] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[rotrf] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[rotrf] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[rotrf] a run dir for $t exists"; return 1; }; done; }
pins() { local fh f h
  sha256sum --check --strict --quiet $T/PINS_ROTRF.txt > /dev/null 2>&1 || { echo "[rotrf] PIN mismatch ($1):"; sha256sum --check --quiet $T/PINS_ROTRF.txt 2>&1 | head -20; return 1; }
  for fh in $SRC; do f=${fh%%=*}; h=${fh#*=}; [ "$(sha256sum $WT/$f | cut -d' ' -f1)" = "$h" ] || { echo "[rotrf] source $f is not at $h ($1)"; return 1; }; done
  echo "[rotrf] PIN OK ($1): $(wc -l < $T/PINS_ROTRF.txt) files, PINS_ROTRF.txt $(sha256sum $T/PINS_ROTRF.txt | cut -c1-16), RO sources at fixed shas"; }
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $T/cmds/$t.cmd) || return 1
  ( E=(env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5)
    echo "GPU=$g"; echo "CMD=$CMD"; cd $WT || exit 1; echo "HEAD=$(git rev-parse --short HEAD)"; date
    echo "ENV GDNA_NUM_SEMANTIC_PARTS=$("${E[@]}" printenv GDNA_NUM_SEMANTIC_PARTS) PYTHONPATH=$("${E[@]}" printenv PYTHONPATH || echo '<unset>') CUDA_VISIBLE_DEVICES=$("${E[@]}" printenv CUDA_VISIBLE_DEVICES)"
    timeout --kill-after=60 "$tmo" "${E[@]}" $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $ld/cells.txt; echo "[rotrf] $t rc=$rc $(date '+%F %T')"; return "$rc"; }
preflight() { local v
  $PY -I $T/gen_rotrf.py --check > /dev/null || { echo "[rotrf] construction check failed"; return 5; }
  pins preflight || return 9
  floor || return 6
  gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || return $v
  nodir "$@" || return 4
  gpufree "${G[@]}" || return 7
  echo "[rotrf] preflight OK $(date '+%F %T'): GPUs ${G[*]} idle, /home free $(( $(df -k --output=avail /home | tail -1) / 1024 )) MiB, no run dir for $*"; return 0; }
run_cells() { local pids=() rc=0 p
  $PY -I $T/check_rotrf.py gate $T/out/smoke || { echo "[rotrf] gate refused"; return 8; }
  pins gate || return 9; floor || return 6; nodir $CC $CN $CF || return 4; gpufree "${G[@]}" || return 7
  mkdir $T/out/cells || return 4
  echo "[rotrf] cells start $(date '+%F %T') GPUs ${G[*]} (COCO ${G[0]} ${TMO_C}s, NUS ${G[1]} ${TMO_N}s, Flickr ${G[2]} ${TMO_F}s)"
  cell ${G[0]} $CC $TMO_C $T/out/cells & pids+=($!); cell ${G[1]} $CN $TMO_N $T/out/cells & pids+=($!); cell ${G[2]} $CF $TMO_F $T/out/cells & pids+=($!)
  for p in "${pids[@]}"; do wait $p || rc=10; done
  echo "[rotrf] cells end $(date '+%F %T') rc=$rc"; [ $rc -eq 0 ] || return 10
  pins after-cells || return 9
  $PY -I $T/check_rotrf.py cells $T/out/cells || return 11
  return 0; }

if [ $MODE = plan ]; then
  preflight $SM $CC $CN $CF; v=$?
  echo "[rotrf] plan: out/smoke $([ -e $T/out/smoke ] && echo EXISTS || echo absent), out/cells $([ -e $T/out/cells ] && echo EXISTS || echo absent)"
  echo "[rotrf] plan: smoke $SM on GPU ${G[0]} (${TMO_SM}s) -> cells $CC GPU ${G[0]} (${TMO_C}s) | $CN GPU ${G[1]} (${TMO_N}s) | $CF GPU ${G[2]} (${TMO_F}s)"
  echo "[rotrf] plan rc=$v (launched nothing)"; exit $v
elif [ $MODE = all ]; then
  [ ! -e $T/out/smoke ] && [ ! -e $T/out/cells ] || { echo "[rotrf] out/smoke or out/cells exists; each mode runs once"; exit 4; }
  preflight $SM $CC $CN $CF; v=$?; [ $v -eq 0 ] || exit $v
  mkdir -p $T/out && mkdir $T/out/smoke || exit 4
  echo "[rotrf] smoke start $(date '+%F %T') GPU ${G[0]}"
  cell "${G[0]}" $SM $TMO_SM $T/out/smoke || { echo "[rotrf] smoke cell failed"; exit 10; }
  pins after-smoke || exit 9
  $PY -I $T/check_rotrf.py smoke $T/out/smoke || exit 11
  run_cells; v=$?; [ $v -eq 0 ] || exit $v
else
  [ -f $T/out/smoke/smoke_ok.json ] || { echo "[rotrf] no smoke_ok.json"; exit 8; }
  [ ! -e $T/out/cells ] || { echo "[rotrf] out/cells exists; each mode runs once"; exit 4; }
  preflight $CC $CN $CF; v=$?; [ $v -eq 0 ] || exit $v
  run_cells; v=$?; [ $v -eq 0 ] || exit $v
fi
echo "[rotrf] $MODE OK $(date '+%F %T')"; exit 0
