#!/usr/bin/env bash
set -uo pipefail
timeout\ 1800\ /home/yschoi/.conda/envs/dna_hashing/bin/python\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCS/cs_embed.py\ /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCS/out/caption_emb_mpnet.npz 
