#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=120 4800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLRM/run_lrm.sh smoke 0\ 1\ 2 
