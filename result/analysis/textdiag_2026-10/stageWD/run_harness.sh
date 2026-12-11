#!/usr/bin/env bash
# usage: run_harness.sh <flickr|coco>   -- fidelity harness + wdiag fidelity comparison on one CPD checkpoint (CPU)
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/cmds
case "$1" in
  flickr) CMD=$C/td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd; CK="$R/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e004"; E=4; T=3000;;
  coco) CMD=$C/td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42.cmd; CK="$R/261124+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044"; E=44; T=5400;;
  *) echo "usage: $0 flickr|coco"; exit 64;;
esac
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
cd "$D"
date; echo "harness $1 e$E"
timeout --kill-after=60 "$T" "$PY" "$D/fidelity_harness.py" --cmd_file "$CMD" --ckpt_dir "$CK" --epoch "$E" --out "$D/records/cpd_$1_e$(printf %03d $E).pt"; rc=$?
echo "harness rc=$rc"; date
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
timeout --kill-after=60 "$T" "$PY" "$D/wdiag.py" fidelity --record "$D/records/cpd_$1_e$(printf %03d $E).pt" --ckpt_dir "$CK" --epoch "$E" --out "$D/out/fidelity_cpd_$1_e$(printf %03d $E).json"; rc=$?
echo "fidelity rc=$rc"; date
exit "$rc"
