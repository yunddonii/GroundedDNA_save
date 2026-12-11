#!/usr/bin/env bash
# (2026-12-03, stageRO seed expansion; copy of stageRO/run_ro_lane.sh, diff run_ro_seed_lane_vs_run_ro_lane.diff: ONLY the command
# directory, the lane directory and the exec manifest path changed; the cell execution line is byte-identical)
# CPD + RO seed cells (s43 / s44), one lane = one GPU, cells run in order, each once (no retry):
#   run_ro_seed_lane.sh GPU LANE_NAME TAG:TIMEOUT_S [TAG:TIMEOUT_S ...]
# Execution form = the T2CT cell runner (cd shared tree, env -u PYTHONPATH -u POSTBIO_DUMP, GDNA_NUM_SEMANTIC_PARTS=5, conda python).
# SEED_EXEC_MANIFEST.json (import closure + entry + runner + wrapper + the 6 cmd files) is verified at lane start (mismatch -> no cell runs, rc 7) and at lane end
# (mismatch -> lane_results=INELIGIBLE and lane rc 8: f6 correction 2, 2026-12-03; the status record is kept). A failed cell is recorded
# and the next independent cell continues. Terminal success = 'lane done rc=0' (seed_completion.py checks every planned lane).
set -uo pipefail
G=$1; LANE=$2; shift 2; WT=/home/yschoi/gdna_textdiag; D=$WT/result/analysis/textdiag_2026-10/stageRO/seeds
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; ST=$D/lanes/$LANE.status; mkdir -p $D/lanes; [ -e $ST ] && { echo "lane status exists: $ST"; exit 6; }
log() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') $*" | tee -a $ST; }
man() { $PY -I $D/../verify_ro_manifest.py $D/SEED_EXEC_MANIFEST.json; }
log "lane start gpu=$G cells=$*"
m0=$(man); log "exec_manifest_start=$m0"; [[ $m0 == OK* ]] || { log "lane done rc=7 reason=manifest_start"; exit 7; }
failed=(); lane_rc=0
for ct in "$@"; do T=${ct%%:*}; TMO=${ct##*:}; CMD=$(cat $D/cmdgen_seeds_20261203/cmds/$T.cmd) || { log "$T rc=2 (no cmd)"; failed+=($T); lane_rc=2; continue; }
  log "$T start timeout=${TMO}s"
  ( cd $WT && timeout --kill-after=60 "$TMO" env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES="$G" GDNA_NUM_SEMANTIC_PARTS=5 $PY ${CMD#python } ) > $D/lanes/$T.log 2>&1; rc=$?
  log "$T rc=$rc"; [ $rc -ne 0 ] && { failed+=($T); lane_rc=$rc; }
done
m1=$(man); log "exec_manifest_end=$m1"; [[ $m1 == OK* ]] || { log "lane_results=INELIGIBLE"; lane_rc=8; }
log "failed_cells=${failed[*]:-none}"; log "lane done rc=$lane_rc"; exit $lane_rc
