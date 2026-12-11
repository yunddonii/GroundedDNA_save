#!/usr/bin/env bash
# Stage T1/T2 chain (rules: stageT12/PREREGISTRATION.md). Bounded waits; exit 1 on any failure.
#  1. wait for the full suite (tmux t12_suite); refuse any FAILED test not in stageT12/known_failures.txt
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: S2c + T2b, --stop_after_epoch 1 -> args.txt flags, nonzero train_loss_cibhash_ntxent
#  4. launch the 12 cells in 12 queues (one per slot, two per GPU), 7,200 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageT12; C=$PWD/$S/cmds
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
mkdir -p $B/cmds; cp $S/PREREGISTRATION.md $S/SOURCE_DIGESTS.txt $S/known_failures.txt $S/mutants_t12.json $B/ 2>/dev/null; cp $S/cmds/*.cmd $B/cmds/
t0=$(date +%s)
until grep -q '^rc=' "$RUNS/t12_suite.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 4000 ] && { echo "TIMEOUT waiting for t12_suite"; exit 1; }; sleep 30; done
grep '^FAILED' $RUNS/t12_suite.log | sed -E 's/ - .*$//' | sort -u > $S/suite_failed.txt; sort -u $S/known_failures.txt > $S/known_sorted.txt
comm -23 $S/suite_failed.txt $S/known_sorted.txt > $S/suite_new_failures.txt
grep -E '[0-9]+ passed' $RUNS/t12_suite.log | tail -1 | tee $S/suite_summary.txt
if [ -s $S/suite_new_failures.txt ]; then echo "NEW suite failures:"; cat $S/suite_new_failures.txt; exit 1; fi
echo "suite: no new failure ($(wc -l < $S/suite_failed.txt) known failures seen)"
pick_gpu() { for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u"); [ "$k" -lt 2 ] && { echo $g; return 0; }; done; return 1; }
g=$(pick_gpu) || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_Tgate_s42.cmd > $S/gate.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_Tgate_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu) || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_coco_Tsmoke_s42.cmd > $S/smoke.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_coco_Tsmoke_s42+* | head -1)
for kv in "cibhash_path-*both" "cibhash_notext_weight-*0.5" "cibhash_dynamic_tau_alpha-*0.9" "cibhash_dynamic_tau_space-*transformed" \
          "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False" "routing_key_source-*packed_residual"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
/home/yschoi/.conda/envs/dna_hashing/bin/python - "$sd" <<'PYEOF' || exit 1
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/log.csv"))); v = float(rows[-1]["train_loss_cibhash_ntxent"])
print("smoke train_loss_cibhash_ntxent", v, "rows", len(rows)); sys.exit(0 if v > 0 else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for arm in T1a T1b T2a T2b; do for s in 42 43 44; do cells+=($C/td1_coco_S2c${arm}_N39_s${s}.cmd); done; done; echo "${#cells[@]} cells"
for g in 0 1 2 3 4 5; do $T t12_qA$g bash $PWD/$Q $g $B 7200 ${cells[$g]} | head -1; $T t12_qB$g bash $PWD/$Q $g $B 7200 ${cells[$((g + 6))]} | head -1; done
echo "run_t12_chain rc=0 $(date '+%F %T')"; exit 0
