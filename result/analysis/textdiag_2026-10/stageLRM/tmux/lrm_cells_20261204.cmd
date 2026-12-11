#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=120 30000 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLRM/run_lrm.sh cells 0\ 1\ 2\ 3\ 4\ 5 
