#!/usr/bin/env bash
set -uo pipefail
nice -n 10 /home/yschoi/.conda/envs/dna_hashing/bin/python cleanup_20261124/cleanup_discarded_ckpts_v4.py run cleanup_20261124/plan_v3.json 164d7cad5e9220304b3918fdee9cce4a5e0eb00fba8d22617cec5d2de295824b 
