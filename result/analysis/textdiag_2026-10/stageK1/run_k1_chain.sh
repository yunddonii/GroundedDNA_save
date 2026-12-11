#!/usr/bin/env bash
# Stage K1' chain (rules: stageK1/PREREGISTRATION.md). Every wait is bounded; exit 1 on any failure.
#  1. wait for the full test suite (tmux k1_suite); refuse if any FAILED test is not in stageK1/known_failures.txt
#  2. gate: the S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: S1v + K1dG0, --stop_after_epoch 1 (COCO) -> args.txt flags, nonzero text_code_kl loss column
#  4. launch the 30 cells in 12 queues (two per GPU), 7,200 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stageK1; C=$PWD/$S/cmds
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012; Q=$TD/stageL/run_queue_main.sh
R=/home/yschoi/GroundedDNA/result
mkdir -p $B/cmds; cp $S/PREREGISTRATION.md $S/SOURCE_DIGESTS.txt $S/known_failures.txt $S/mutants_k1.json $B/; cp $S/cmds/*.cmd $B/cmds/
t0=$(date +%s)
until grep -q '^rc=' "$RUNS/k1_suite.status" 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 4000 ] && { echo "TIMEOUT waiting for k1_suite"; exit 1; }; sleep 30; done
grep '^FAILED' $RUNS/k1_suite.log | sed -E 's/ - .*$//' | sort -u > $S/suite_failed.txt
sort -u $S/known_failures.txt > $S/known_sorted.txt
comm -23 $S/suite_failed.txt $S/known_sorted.txt > $S/suite_new_failures.txt
grep -E '[0-9]+ passed' $RUNS/k1_suite.log | tail -1 | tee $S/suite_summary.txt
if [ -s $S/suite_new_failures.txt ]; then echo "NEW suite failures:"; cat $S/suite_new_failures.txt; exit 1; fi
echo "suite: no new failure ($(wc -l < $S/suite_failed.txt) known failures seen)"
pick_gpu() { for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u"); [ "$k" -lt 2 ] && { echo $g; return 0; }; done; return 1; }
g=$(pick_gpu) || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_K1gate_s42.cmd > $S/gate.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_K1gate_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu) || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_coco_K1smoke_s42.cmd > $S/smoke.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_coco_K1smoke_s42+* | head -1)
for kv in "text_code_kl_share-*0.5" "text_code_kl_share_tau-*0.025" "text_code_kl_path-*notext" "disable_global_gate-*True" \
          "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False" "routing_key_source-*packed_dense" "patch_value_source-*dense"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
/home/yschoi/.conda/envs/dna_hashing/bin/python - "$sd" <<'PYEOF' || exit 1
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] + "/log.csv")))
v = float(rows[-1]["train_loss_text_code_kl"]); print("smoke train_loss_text_code_kl", v, "rows", len(rows))
sys.exit(0 if v > 0 else 1)
PYEOF
grep -q "path_consistency\] no-text forward returned" $B/td1_coco_K1smoke_s42.log && { echo "smoke: routing-mode check failed"; exit 1; }
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for base in S1v S2c; do for arm in G0 K1t K1tG0 K1d K1dG0; do for s in 42 43 44; do cells+=($C/td1_coco_${base}${arm}_N39_s${s}.cmd); done; done; done
echo "${#cells[@]} cells"
for g in 0 1 2 3 4 5; do qa=(); qb=()
  for k in "${!cells[@]}"; do [ $((k % 6)) -eq $g ] && { [ $(( (k / 6) % 2 )) -eq 0 ] && qa+=(${cells[$k]}) || qb+=(${cells[$k]}); }; done
  $T k1_qA$g bash $PWD/$Q $g $B 7200 "${qa[@]}" | head -1
  $T k1_qB$g bash $PWD/$Q $g $B 7200 "${qb[@]}" | head -1
done
echo "run_k1_chain rc=0 $(date '+%F %T')"
exit 0
