#!/usr/bin/env bash
# smoke + positive control of cwm_score.py on COCO s42 e044 (CPU): D must reproduce the logged eval mAP@R; MX must fire.
set -u
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10 || exit 90
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; S=stageRA/cwm_smoke
E="/home/yschoi/GroundedDNA/result/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044"
rc=0
for m in D MX; do
  timeout 3600 nice -n 10 env -u PYTHONPATH OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY stageRA/cwm_score.py --mode $m -- stagePD/offline_mideval.py --result_dir "$E" --out $S/mideval_$m.json > $S/mideval_$m.log 2>&1 || rc=1
  tail -2 $S/mideval_$m.log
done
exit $rc
