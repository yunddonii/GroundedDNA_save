#!/usr/bin/env bash
set -uo pipefail
bash -c bash\ /home/yschoi/gdna_bb_dev/t2ct_20261129/run_suite_t2ct.sh\ /home/yschoi/gdna_bb_dev/t2ct_20261129/src\ /home/yschoi/gdna_bb_dev/t2ct_20261129/suite_snap_v2\;\ a=\$\?\;\ bash\ /home/yschoi/gdna_bb_dev/t2ct_20261129/run_suite_t2ct.sh\ /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/t2ct_pristine_src\ /home/yschoi/gdna_bb_dev/t2ct_20261129/suite_pristine_v2\;\ b=\$\?\;\ echo\ \"seq\ rc\ snap=\$a\ pristine=\$b\"\;\ \[\ \$a\ -eq\ 0\ \]\ \&\&\ \[\ \$b\ -eq\ 0\ \] 
