#!/usr/bin/env bash
set -uo pipefail
nice -n 10 /home/yschoi/.conda/envs/dna_hashing/bin/python cleanup_20261124/cleanup_discarded_ckpts.py run 
