#!/usr/bin/env bash
# PCR orchestration: preflight -> 6 cells and scoring ONLY if preflight exits 0. Exits with the failing status.
#   run_pcr_chain.sh "<6 gpus>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCR
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
bash $K/run_pcr.sh preflight "${G[*]}"; rc=$?
if [ $rc -ne 0 ]; then now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCR: preflight FAILED rc=%s; nothing launched; log /data/yschoi/gdna_p3exec_authority/runs/pcr_cells.log ===\n' "$now" "$rc" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; exit "$rc"; fi
bash $K/run_pcr.sh all "${G[*]}"; exit $?
