#!/usr/bin/env bash
# (2026-12-03, RO score package verification) real one-cell smoke of the NEW mechanism tool on a BASE checkpoint (CURB nus e009 s42),
# with the runner's exact command line (CPU, 8 threads, same env, -I), output in a scratch dir. Reads base values only.
# Usage: smoke_mech_base.sh <scratch_out.json>
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; R=$TD/stageRO/score; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
EPD=/home/yschoi/GroundedDNA/result/261129+nuswide_setting1_td1_nus_V6fK64apG0PSCURB_N59_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$TD" || exit 2
mo=$1; thr=8; rd=shared; ts=0
echo "START $(date '+%F %T %Z')"
timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS="$thr" MKL_NUM_THREADS="$thr" nice -n 10 "$PY" -I "$R/ro_mech.py" \
  --ckpt_dir "$EPD" --expect_readout "$rd" --expect_tsot "$ts" --out "$mo" > "${mo%.json}.log" 2>&1
rc=$?; echo "END $(date '+%F %T %Z') rc=$rc"; tail -2 "${mo%.json}.log"; exit $rc
