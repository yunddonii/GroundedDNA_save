#!/usr/bin/env bash
# (2026-11-30) CPD refit runner. Training only (train split, val_split_ratio 0, selection_mode refit); no official code, metric or label.
# Cell launch copied from stageTCX/run_tcx.sh cell(). Commands: stageCPDT/cmds (gen_cpdrf.py --check must pass).
#   run_cpdrf.sh smoke G            COCO CPD refit smoke1 (epochs 0-1) on GPU G -> check_cpdrf.py smoke
#   run_cpdrf.sh cells "G0 .. G5"   six queues: G0-G2 COCO s42/43/44; G3-G5 NUS s42/43/44 then Flickr s42/43/44 -> check_cpdrf.py cells
# Runs once per mode (out/<mode> must be absent); no retry; exits non-zero on any failure.
# rc: 2 usage, 4 output / run dir exists, 5 construction check, 6 disk, 7 GPU busy or query failed, 10 cell(s) failed, 11 checks failed
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python
R=/home/yschoi/GroundedDNA/result; WR=/home/yschoi/gdna_textdiag/result
MODE=${1:-}; ARG=${2:-}
case $MODE in smoke|cells) ;; *) echo "usage: run_cpdrf.sh smoke G | cells \"G0 G1 G2 G3 G4 G5\""; exit 2;; esac
OUT=$T/out/$MODE
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[cpdrf] /home free $fm MiB < 22528"; return 1; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[cpdrf] GPU query failed"; return 1; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[cpdrf] GPU $g query failed"; return 1; }
    echo "$apps" | grep -q "$u" && { echo "[cpdrf] GPU $g busy"; return 1; }; done; return 0; }
gpuvalid() { local VALID g; declare -A SEEN; VALID=$(nvidia-smi --query-gpu=index --format=csv,noheader) || { echo "[cpdrf] GPU index query failed"; return 7; }
  for g in "$@"; do [[ "$g" =~ ^[0-9]+$ ]] && echo "$VALID" | tr -d ' ' | grep -qx "$g" || { echo "[cpdrf] not a GPU index: $g"; return 2; }
    [ -z "${SEEN[$g]:-}" ] || { echo "[cpdrf] GPU $g given twice"; return 2; }; SEEN[$g]=1; done; return 0; }
nodir() { local t; for t in "$@"; do [ "$(ls -d $R/*_${t}+bs+* $WR/*_${t}+bs+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "[cpdrf] a run dir for $t exists"; return 1; }; done; }
cell() { local g=$1 t=$2 tmo=$3 ld=$4 CMD rc; CMD=$(cat $T/cmds/$t.cmd) || return 1
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $ld/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $ld/cells.txt; echo "[cpdrf] $t rc=$rc $(date '+%F %T')"; return "$rc"; }
queue() { local g=$1; shift; local t tmo; for t in "$@"; do case $t in *coco*) tmo=7200;; *nus*) tmo=2400;; *) tmo=1800;; esac
  cell "$g" "$t" "$tmo" "$OUT" || return 1; done; }

[ ! -e $OUT ] || { echo "[cpdrf] $OUT exists; each mode runs once"; exit 4; }
$PY -I $T/gen_cpdrf.py --check > /dev/null || { echo "[cpdrf] construction check failed"; exit 5; }
floor || exit 6
read -ra G <<< "$ARG"
C=td1_coco_V6c1fK64apG0PSLT10W15CPDRF; N=td1_nus_V6fK64apG0PSCPDRF; F=td1_flickr_V6fK64apG0PSCPDRF
if [ $MODE = smoke ]; then
  [ ${#G[@]} -eq 1 ] || { echo "give 1 GPU"; exit 2; }
  gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
  nodir ${C}_smoke1_s42 || exit 4; gpufree "${G[@]}" || exit 7; mkdir -p $OUT || exit 4
  echo "[cpdrf] smoke start $(date '+%F %T') GPU ${G[0]}"
  cell "${G[0]}" ${C}_smoke1_s42 1800 $OUT || { echo "[cpdrf] smoke cell failed"; exit 10; }
  $PY -I $T/check_cpdrf.py smoke $OUT || exit 11
else
  [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  gpuvalid "${G[@]}"; v=$?; [ $v -eq 0 ] || exit $v
  [ -f $T/out/smoke/smoke_ok.json ] || { echo "[cpdrf] no smoke_ok"; exit 8; }
  ALL=(); for s in 42 43 44; do ALL+=(${C}_N44_s$s ${N}_N9_s$s ${F}_N9_s$s); done
  nodir "${ALL[@]}" || exit 4; gpufree "${G[@]}" || exit 7; mkdir -p $OUT || exit 4
  echo "[cpdrf] cells start $(date '+%F %T') GPUs ${G[*]}"; pids=()
  queue ${G[0]} ${C}_N44_s42 & pids+=($!); queue ${G[1]} ${C}_N44_s43 & pids+=($!); queue ${G[2]} ${C}_N44_s44 & pids+=($!)
  queue ${G[3]} ${N}_N9_s42 ${F}_N9_s42 & pids+=($!); queue ${G[4]} ${N}_N9_s43 ${F}_N9_s43 & pids+=($!); queue ${G[5]} ${N}_N9_s44 ${F}_N9_s44 & pids+=($!)
  rc=0; for p in "${pids[@]}"; do wait $p || rc=10; done
  echo "[cpdrf] cells end $(date '+%F %T') rc=$rc"; [ $rc -eq 0 ] || exit 10
  $PY -I $T/check_cpdrf.py cells $OUT || exit 11
fi
echo "[cpdrf] $MODE OK $(date '+%F %T')"
