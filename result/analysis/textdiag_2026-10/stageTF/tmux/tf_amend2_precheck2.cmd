#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /\ \&\&\ CUDA_VISIBLE_DEVICES=\ timeout\ --kill-after=60\ 3600\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ -I\ -B\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/precheck/precheck_amend2.py\ /tmp/claude-1003/s/188552557628/scratchpad/amend2_pre_2\ \>\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/precheck/precheck_amend2.out\ 2\>\&1\;\ rc=\$\?\;\ echo\ rc=\$rc\ \>\>\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF/precheck/precheck_amend2.out\;\ exit\ \$rc 
