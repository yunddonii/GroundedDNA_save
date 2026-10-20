# Addendum P, NUS-WIDE: 9 K64apG0 cells on the s2cond cache (smokes done 2026-10-20: OFF bit-identical, 5-epoch ON smoke ok).
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_p
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt || { echo "source changed since the amendment-8 pin"; exit 1; }
for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  [ "$k" -eq 0 ] || { echo "GPU $g busy ($k processes)"; exit 1; }; done
q=( "td1_nus_S2condK64apG0_N14_s42" "td1_nus_S2condK64apG0_N14_s43" "td1_nus_S2condK64apG0_N14_s44"
    "td1_nus_S2condK64apG0_N9_s42 td1_nus_S2condK64apG0P_N9_s42" "td1_nus_S2condK64apG0_N9_s43 td1_nus_S2condK64apG0P_N9_s43"
    "td1_nus_S2condK64apG0_N9_s44 td1_nus_S2condK64apG0P_N9_s44" )
n=0; for i in 0 1 2 3 4 5; do files=(); for t in ${q[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; files+=($C/$t.cmd); n=$((n+1)); done
  $T pdp_nus_q$i bash $PWD/$Q $i $B 10800 "${files[@]}" | head -1; done
[ $n -eq 9 ] || { echo "expected 9 cells, got $n"; exit 1; }
echo 6 > $S/n_queues_p_nus.txt; echo "run_pd_p_nus rc=0 $(date '+%F %T')"; exit 0
