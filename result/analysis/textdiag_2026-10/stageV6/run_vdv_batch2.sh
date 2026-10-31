#!/usr/bin/env bash
# Addendum DV, batch 2 fallback (2026-10-28): run_vdv_chain.sh guards batch 2 at 26 GB free; after batch 1 the disk is expected near 25 GB,
# so the chain may stop there. This script waits for the chain to exit; if the chain did NOT launch batch 2 (no n_queues_vdv.txt) and batch 1
# finished cleanly (vdv_q0..2 rc=0), it launches the three AA2-DV cells under the 20 GB rule (each COCO cell peaks at ~1.8 GB):
#   free >= 25.4 GB -> 3 queues at once (vdv_q3, vdv_q4, vdv_q5);
#   free >= 23.6 GB -> vdv_q3 and vdv_q4 now, vdv_q5 starts when vdv_q3 has finished (its best copy pruned);
#   otherwise stop. Then writes n_queues_vdv.txt (post_vdv.sh waits for it). Every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_dv; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PL=$B/pruned_best_checkpoints_20261028_dv.txt
t0=$(date +%s)
until grep -q '^rc=' $RUNS/vdv_chain.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "TIMEOUT waiting for vdv_chain"; exit 1; }; sleep 60; done
echo "vdv_chain exited: $(grep '^rc=' $RUNS/vdv_chain.status) $(date '+%F %T')"
if [ -s $V/n_queues_vdv.txt ]; then echo "the chain launched batch 2 itself; nothing to do"; exit 0; fi
for i in 0 1 2; do grep -q '^rc=0' $RUNS/vdv_q$i.status 2>/dev/null || { echo "batch 1 queue vdv_q$i not rc=0; not launching batch 2"; exit 1; }; done
for i in 3 4 5; do tmux has-session -t vdv_q$i 2>/dev/null && { echo "vdv_q$i already exists"; exit 1; }; done
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
fk=$(df -k --output=avail /home | tail -1); mb=$((fk / 1024)); echo "disk: $mb MB free"
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "3 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
f() { echo $C/td1_coco_V6c1fK64apG0PSAe15DV_N44_s$1.cmd; }
for s in 42 43 44; do [ -s $(f $s) ] || { echo "missing $(f $s)"; exit 1; }; done
if [ $mb -ge $((25400 * 1024 / 1000)) ]; then
  $T vdv_q3 env PRUNE_LOG=$PL bash $LQ ${G[0]} 10800 $(f 42) | head -1
  $T vdv_q4 env PRUNE_LOG=$PL bash $LQ ${G[1]} 10800 $(f 43) | head -1
  $T vdv_q5 env PRUNE_LOG=$PL bash $LQ ${G[2]} 10800 $(f 44) | head -1
  echo "batch 2: 3 cells at once"
elif [ $mb -ge $((23600 * 1024 / 1000)) ]; then
  $T vdv_q3 env PRUNE_LOG=$PL bash $LQ ${G[0]} 10800 $(f 42) | head -1
  $T vdv_q4 env PRUNE_LOG=$PL bash $LQ ${G[1]} 10800 $(f 43) | head -1
  $T vdv_q5 bash -c "t=\$(date +%s); until grep -q '^rc=' $RUNS/vdv_q3.status 2>/dev/null; do [ \$(( \$(date +%s) - t )) -gt 14400 ] && exit 1; sleep 60; done; env PRUNE_LOG=$PL bash $LQ ${G[0]} 10800 $(f 44)" | head -1
  echo "batch 2: 2 cells now, the third after vdv_q3 (same GPU ${G[0]})"
else
  echo "disk $mb MB < 23.6 GB: not launching batch 2"; exit 1
fi
echo 6 > $V/n_queues_vdv.txt
echo "batch 2 launched by run_vdv_batch2.sh $(date '+%F %T')"
