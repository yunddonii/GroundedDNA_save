#!/usr/bin/env bash
set -uo pipefail
bash -c timeout\ --kill-after=60\ 7200\ bash\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/smoke_recheck_v2.sh 
