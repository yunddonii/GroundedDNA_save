#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/v22_check\ \&\&\ timeout\ -k\ 30\ 1800\ bash\ run_sandboxed.sh\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ -I\ -B\ -m\ pytest\ -p\ no:cacheprovider\ -q\ -rA\ --basetemp=/tmp/claude-1003/s/188552557628/scratchpad/pt_v22_entry_1/bt\ test_sr_score_v22_entry.py\ \>\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/v22_check/out_20261211/entry_tests_1.log\ 2\>\&1 
