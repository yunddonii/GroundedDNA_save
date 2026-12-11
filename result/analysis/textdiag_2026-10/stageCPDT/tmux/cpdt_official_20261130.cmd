#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=120 50400 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT/run_cpdt_official.sh all 0\ 1\ 2 
