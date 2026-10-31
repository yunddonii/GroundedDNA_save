#!/usr/bin/env bash
# Addendum AA2 chain (2026-10-26, frozen CLIP-space routing with a CLIP-scale epsilon, MS-COCO N44): pin amend14 must hold (no code change since
# suite14) and the router snapshot must match -> disk guard (>= 12 GB free) -> 6 cells (AA2-015 and AA2-010, seeds 42-44) as 6 queues of 1 on free GPUs
# (tmux vaa2_q0..vaa2_q5) -> n_queues_vaa2.txt -> post_vaa2.sh coco (tmux vaa2_post; it first checks every run's train losses are finite).
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_aa2; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261025
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend14.txt || { echo "source changed since the amendment-14 pin"; exit 1; }
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs: $f"; exit 1; }; done
echo "pin amend14 holds; snapshot $SNAP matches"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((12 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < 12 GB; not launching"; exit 1; }
echo "disk before cells: $((fk / 1024 / 1024)) GB free"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_aa2; cp $C/*.cmd $B/cmds_aa2/
QS=(td1_coco_V6c1fK64apG0PSAe15_N44_s42 td1_coco_V6c1fK64apG0PSAe10_N44_s42 td1_coco_V6c1fK64apG0PSAe15_N44_s43
    td1_coco_V6c1fK64apG0PSAe10_N44_s43 td1_coco_V6c1fK64apG0PSAe15_N44_s44 td1_coco_V6c1fK64apG0PSAe10_N44_s44)
for i in 0 1 2 3 4 5; do
  [ -s $C/${QS[$i]}.cmd ] || { echo "missing ${QS[$i]}"; exit 1; }
  $T vaa2_q$i bash $Q ${G[$i]} $B 10800 $C/${QS[$i]}.cmd | head -1
done
echo 6 > $V/n_queues_vaa2.txt
$T vaa2_post bash $PWD/$V/post_vaa2.sh coco | head -1
echo "launched 6 COCO AA2 cells and the post $(date '+%F %T')"
