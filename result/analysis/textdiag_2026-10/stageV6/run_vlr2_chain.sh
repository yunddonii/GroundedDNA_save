#!/usr/bin/env bash
# Addendum LR2 chain (2026-10-27, cosine LR horizon 20 on the adopted recipe, NUS / Flickr N9): pin amend15 must hold -> disk guard (>= 15 GB
# free) -> 6 cells as 3 queues of 2 (NUS + Flickr per seed; run_lr_queue.sh deletes each finished cell's best copy) -> n_queues_vlr2.txt -> the
# two posts (post_vlr2.sh nus / flickr25k). Every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_lr2; QQ=$PWD/$V/run_lr_queue.sh
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend15.txt || { echo "source changed since the amendment-15 pin"; exit 1; }
echo "pin amend15 holds"
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((15 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < 15 GB; not launching"; exit 1; }
echo "disk before cells: $((fk / 1024 / 1024)) GB free"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "3 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_lr2; cp $C/*.cmd $B/cmds_lr2/
QS=("td1_nus_V6fK64apG0PSL2_N9_s42 td1_flickr_V6fK64apG0PSL2_N9_s42" "td1_nus_V6fK64apG0PSL2_N9_s43 td1_flickr_V6fK64apG0PSL2_N9_s43"
    "td1_nus_V6fK64apG0PSL2_N9_s44 td1_flickr_V6fK64apG0PSL2_N9_s44")
for i in 0 1 2; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T vlr2_q$i env PRUNE_LOG=$B/pruned_best_checkpoints_20261027_lr2.txt bash $QQ ${G[$i]} 10800 "${args[@]}" | head -1   # env inside the session command: tmux runs it in the server environment
done
echo 3 > $V/n_queues_vlr2.txt
for ds in nus flickr25k; do $T vlr2_post_$ds bash $PWD/$V/post_vlr2.sh $ds | head -1; done
echo "launched 6 LR2 cells and the two posts $(date '+%F %T')"
