#!/usr/bin/env bash
# FIXED-SGP LR05 orchestration (decision_sgp_storage_and_terminal_r2_20261105 section 2): the two-epoch route smoke, then the pilot ONLY if the smoke exits 0. Exits with the failing status.
#   run_lr05_chain.sh "<gpuA> <gpuB>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6/fixed_sgp_lr05
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 2 ] || { echo "give 2 GPUs"; exit 2; }
bash $K/run_lr05.sh smoke ${G[0]}; rc=$?
if [ $rc -ne 0 ]; then
  now=$(date '+%Y-%m-%d %H:%M KST'); echo "route smoke failed rc=$rc -> pilot NOT started"
  printf '\n=== %s — [status only] fixed_sgp_lr05 route smoke FAILED rc=%s; pilot NOT started; log /data/yschoi/gdna_p3exec_authority/runs/lr05_cells.log ===\n' "$now" "$rc" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt
  printf '%s\n' "- $now: fixed_sgp_lr05 route smoke failed rc=$rc; pilot not started." >> /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/STATE.md
  exit "$rc"
fi
bash $K/run_lr05.sh all "${G[0]} ${G[1]}"; exit $?
