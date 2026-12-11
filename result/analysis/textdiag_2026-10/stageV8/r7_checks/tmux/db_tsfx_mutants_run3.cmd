#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_bb_dev/db_text_suffix_20261125\ \&\&\ env\ -u\ PYTHONPATH\ timeout\ 5400\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ mutants_clip_text_suffix.py\ /home/yschoi/gdna_bb_dev/db_text_suffix_20261125/src\ 2\>\&1\ \|\ tee\ /home/yschoi/gdna_bb_dev/db_text_suffix_20261125/mutants_clip_text_suffix_run3.log\;\ exit\ \$\{PIPESTATUS\[0\]\} 
