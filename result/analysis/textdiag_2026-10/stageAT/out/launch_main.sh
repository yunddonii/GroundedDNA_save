#!/usr/bin/env bash
# 17 remaining entries over GPUs 0-5 (cur_coco_s42 = the v2 smoke entry, same tool sha). Exit = number of failed GPU lanes.
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; R=$TD/stageAT/run_at.sh
bash $R 0 cur_nus_s42 cur_flickr_s42 cur_coco_s43 & p0=$!
bash $R 1 cur_nus_s43 cur_flickr_s43 cur_coco_s44 & p1=$!
bash $R 2 cur_nus_s44 cur_flickr_s44 & p2=$!
bash $R 3 cpd_coco_s42 cpd_nus_s42 cpd_flickr_s42 & p3=$!
bash $R 4 cpd_coco_s43 cpd_nus_s43 cpd_flickr_s43 & p4=$!
bash $R 5 cpd_coco_s44 cpd_nus_s44 cpd_flickr_s44 & p5=$!
f=0; for p in $p0 $p1 $p2 $p3 $p4 $p5; do wait $p || f=$((f+1)); done; exit $f
