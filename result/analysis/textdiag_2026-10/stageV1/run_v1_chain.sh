#!/usr/bin/env bash
# T2-V1 orchestration (decision_d1_completed_v1_conditional_20261105 section 4): preflight -> smoke on the first GPU -> full cells ONLY if each previous step exits 0. Exits with the failing status.
#   run_v1_chain.sh "<gA> <gB> <gC>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV1
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageV1: %s ===\n' "$now" "$1" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; printf '%s\n' "- $now: stageV1: $1" >> /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/STATE.md; }
bash $K/run_v1.sh preflight "${G[*]}"; rc=$?
if [ $rc -ne 0 ]; then note "preflight FAILED rc=$rc; nothing launched; log /data/yschoi/gdna_p3exec_authority/runs/v1_cells.log"; exit "$rc"; fi
note "preflight passed; launching the two Flickr smokes on GPU ${G[0]}"
bash $K/run_v1.sh smoke ${G[0]}; rc=$?
if [ $rc -ne 0 ]; then note "smoke FAILED rc=$rc; full cells NOT started; no repeat; log /data/yschoi/gdna_p3exec_authority/runs/v1_cells.log"; exit "$rc"; fi
bash $K/run_v1.sh all "${G[*]}"; exit $?
