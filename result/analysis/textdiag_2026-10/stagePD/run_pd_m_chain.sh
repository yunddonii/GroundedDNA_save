#!/usr/bin/env bash
# Stage PD addendum M chain (NUS N14: K64apG0 + matched text-OFF). Bounded waits; exit 1 on any failure.
#  1. the amendment-7 pin unchanged (no source change since suite7b / mutants 45/45 / gate PDgate9)
#  2. no smoke: both paths ran in addendum L at N9
#  3. launch the 6 cells on free GPU slots (at most 2 per GPU), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_m
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_m; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_m/*.cmd $B/cmds_m/
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend7.txt || { echo "source changed since the amendment-7 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
cells=(); for c in nus_S2cK64apG0_N14 nus_S2cK64G0OFF_N14; do for s in 42 43 44; do cells+=($C/td1_${c}_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 6 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 6 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 5); do $T pdm_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 6 > $S/n_queues_m.txt
echo "run_pd_m_chain rc=0 $(date '+%F %T')"; exit 0
