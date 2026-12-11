#!/usr/bin/env bash
# PCS orchestration, generated from the PCM chain: preflight -> one smoke on the first GPU -> 3 cells ONLY if each previous step exits 0. Exits with the failing status.
#   run_pcs_chain.sh "<3 gpus>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCS
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCS: %s ===\n' "$now" "$1" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; printf '%s\n' "- $now: stagePCS: $1" >> /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/STATE.md; }
bash $K/run_pcs.sh preflight "${G[*]}"; rc=$?
if [ $rc -ne 0 ]; then note "preflight FAILED rc=$rc; nothing launched; log /data/yschoi/gdna_p3exec_authority/runs/pcs_cells.log"; exit "$rc"; fi
note "preflight passed; launching the Flickr smoke on GPU ${G[0]}"
bash $K/run_pcs.sh smoke ${G[0]}; rc=$?
if [ $rc -ne 0 ]; then note "smoke FAILED rc=$rc; full cells NOT started; no repeat; log /data/yschoi/gdna_p3exec_authority/runs/pcs_cells.log"; exit "$rc"; fi
bash $K/run_pcs.sh all "${G[*]}"; exit $?
