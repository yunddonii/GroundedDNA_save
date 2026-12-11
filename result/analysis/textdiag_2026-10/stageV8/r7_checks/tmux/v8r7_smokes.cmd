#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10\ \&\&\ bash\ stageV8/run_step.sh\ smoke\ G1V13\ 0\;\ g=\$\?\;\ echo\ \"G1V13\ smoke\ rc=\$g\"\;\ \[\ \$g\ -eq\ 0\ \]\ \|\|\ exit\ \$g\;\ bash\ stageV8/run_step.sh\ smoke\ HPL\ 1\ \&\ p1=\$\!\;\ bash\ stageV8/run_step.sh\ smoke\ SDC\ 2\;\ r2=\$\?\;\ wait\ \$p1\;\ r1=\$\?\;\ echo\ \"HPL\ smoke\ rc=\$r1\;\ SDC\ smoke\ rc=\$r2\"\;\ \[\ \$r1\ -eq\ 0\ \]\ \&\&\ \[\ \$r2\ -eq\ 0\ \] 
