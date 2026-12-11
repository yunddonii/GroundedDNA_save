#!/usr/bin/env bash
# PCM orchestration, generated from the V1 chain: preflight -> smoke on the first GPU -> 6 cells ONLY if each previous step exits 0. Exits with the failing status.
#   run_pcm_chain.sh "<6 gpus>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCM
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCM: %s ===\n' "$now" "$1" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; printf '%s\n' "- $now: stagePCM: $1" >> /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/STATE.md; }
bash $K/run_pcm.sh preflight "${G[*]}"; rc=$?
if [ $rc -ne 0 ]; then note "preflight FAILED rc=$rc; nothing launched; log /data/yschoi/gdna_p3exec_authority/runs/pcm_cells.log"; exit "$rc"; fi
note "preflight passed; launching the two Flickr smokes on GPU ${G[0]}"
bash $K/run_pcm.sh smoke ${G[0]}; rc=$?
if [ $rc -ne 0 ]; then note "smoke FAILED rc=$rc; full cells NOT started; no repeat; log /data/yschoi/gdna_p3exec_authority/runs/pcm_cells.log"; exit "$rc"; fi
bash $K/run_pcm.sh all "${G[*]}"; exit $?
