#!/usr/bin/env bash
set -uo pipefail
bash -c cd\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/text_prefix/tests\ \&\&\ env\ -u\ PYTHONPATH\ CUDA_VISIBLE_DEVICES=\ timeout\ 3600\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ mutants_text_prefix.py\ 2\>\&1\ \|\ tee\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/text_prefix/tests/mutants_text_prefix_run4.log\;\ exit\ \$\{PIPESTATUS\[0\]\} 
