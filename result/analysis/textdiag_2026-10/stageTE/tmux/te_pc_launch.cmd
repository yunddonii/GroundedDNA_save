#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /tmp\ \&\&\ timeout\ --kill-after=30\ 5400\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ -I\ -B\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE/precheck/precheck_launch_te.py\ /tmp/claude-1003/s/188552557628/scratchpad/te_pc_launch_002329\ \>\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE/precheck/precheck_launch_te.out\ 2\>\&1\;\ rc=\$\?\;\ echo\ rc=\$rc\ \>\>\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE/precheck/precheck_launch_te.out\;\ exit\ \$rc 
