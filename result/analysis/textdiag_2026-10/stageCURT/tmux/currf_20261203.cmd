#!/usr/bin/env bash
set -uo pipefail
timeout --kill-after=120 9600 bash -c bash\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCURT/run_currf.sh\ smoke\ 0\ \&\&\ bash\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCURT/run_currf.sh\ cells\ \'0\ 1\ 2\' 
