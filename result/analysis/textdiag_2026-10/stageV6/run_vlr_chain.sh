#!/usr/bin/env bash
# Addendum LR1 chain (2026-10-26, cosine LR horizon N+1 on the adopted recipe): pin amend14 must hold -> disk guard (>= 15 GB free) -> 9 cells as
# 6 queues (3 COCO queues of 1, 3 NUS+Flickr queues of 2; run_lr_queue.sh deletes each finished cell's best copy) -> n_queues_vlr.txt -> the three
# posts (post_vlr.sh nus / flickr25k / coco). Every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_lr1; QQ=$PWD/$V/run_lr_queue.sh
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend14.txt || { echo "source changed since the amendment-14 pin"; exit 1; }
echo "pin amend14 holds"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((15 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < 15 GB; not launching"; exit 1; }
echo "disk before cells: $((fk / 1024 / 1024)) GB free"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_lr1; cp $C/*.cmd $B/cmds_lr1/
QS=("td1_coco_V6c1fK64apG0PSL_N44_s42" "td1_coco_V6c1fK64apG0PSL_N44_s43" "td1_coco_V6c1fK64apG0PSL_N44_s44"
    "td1_nus_V6fK64apG0PSL_N9_s42 td1_flickr_V6fK64apG0PSL_N9_s42" "td1_nus_V6fK64apG0PSL_N9_s43 td1_flickr_V6fK64apG0PSL_N9_s43"
    "td1_nus_V6fK64apG0PSL_N9_s44 td1_flickr_V6fK64apG0PSL_N9_s44")
for i in 0 1 2 3 4 5; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T vlr_q$i bash $QQ ${G[$i]} 10800 "${args[@]}" | head -1
done
echo 6 > $V/n_queues_vlr.txt
for ds in nus flickr25k coco; do $T vlr_post_$ds bash $PWD/$V/post_vlr.sh $ds | head -1; done
echo "launched 9 LR1 cells and the three posts $(date '+%F %T')"
