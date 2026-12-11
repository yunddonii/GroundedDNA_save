#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=120 21600 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCURT/official/run_curt_official.sh all 0\ 1\ 2 
