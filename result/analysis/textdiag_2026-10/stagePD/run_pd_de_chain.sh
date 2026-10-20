#!/usr/bin/env bash
# Stage PD addenda D/E chain. Bounded waits; exit 1 on any failure.
#  1. suite pdd_suite5: no FAILED test outside known_failures.txt; source = the amendment-5 pin
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: Flickr N4 seed 42 + PD1m + --epoch_checkpoint_every 5 -> flags, eval columns, no swallowed mid-eval error,
#     epoch_ckpt/e004 present (slim, sidecar epoch 4, args.txt) and equal to the final epoch-4 checkpoint on every slim tensor
#  4. launch the 9 E cells (one slot each, spread first) and the 24 D offline-student jobs (3 queues on the next slots)
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_e
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_e; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $S/offline_jobs_d.txt $B/ 2>/dev/null; cp $S/cmds_e/*.cmd $B/cmds_e/
t0=$(date +%s)
until grep -q '^rc=' "$RUNS/pdd_suite5.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 4000 ] && { echo "TIMEOUT waiting for pdd_suite5"; exit 1; }; sleep 30; done
grep '^FAILED' $RUNS/pdd_suite5.log | sed -E 's/ - .*$//' | sort -u > $S/suite5_failed.txt; sort -u $S/known_failures.txt > $S/known_sorted.txt
comm -23 $S/suite5_failed.txt $S/known_sorted.txt > $S/suite5_new_failures.txt
grep -E '[0-9]+ passed' $RUNS/pdd_suite5.log | tail -1 | tee $S/suite5_summary.txt
if [ -s $S/suite5_new_failures.txt ]; then echo "NEW suite failures:"; cat $S/suite5_new_failures.txt; exit 1; fi
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend5.txt || { echo "source changed since the amendment-5 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate5_s42.cmd > $S/gate_de.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate5_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDEsmoke_s42.cmd > $S/smoke_de.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDEsmoke_s42+* | head -1)
for kv in "free_router-*anchors" "plan_distill_target-*postmask" "epoch_checkpoint_every-*5" "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDEsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDEsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, json, os, sys, torch
rd = sys.argv[1]; e = os.path.join(rd, "epoch_ckpt", "e004")
rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != ""
full = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
slim = torch.load(os.path.join(e, "model_state_dict.pth"), map_location="cpu", weights_only=False)
md = json.load(open(os.path.join(e, "model_state_dict.pth.runtime.json")))
eq = all(torch.equal(slim[k], full[k]) for k in slim)
print("smoke: epoch ckpt keys", len(slim), "MB", round(os.path.getsize(os.path.join(e, "model_state_dict.pth")) / 1e6, 1), "sidecar epoch", md["checkpoint_epoch_zero_based"],
      "equal to final", eq, "no backbone", not any(k.startswith("backbone.") for k in slim), "args.txt", os.path.exists(os.path.join(e, "args.txt")))
ok = ok and eq and md["checkpoint_epoch_zero_based"] == 4 and not any(k.startswith("backbone.") for k in slim) and os.path.exists(os.path.join(e, "args.txt"))
ok = ok and os.listdir(os.path.join(rd, "epoch_ckpt")) == ["e004"]
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for ds_n in coco_N44 nus_N19 flickr_N19; do for s in 42 43 44; do cells+=($C/td1_${ds_n%_*}_S2cPD1mE_${ds_n#*_}_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 12 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 12 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 8); do $T pde_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
for q in 0 1 2; do $T pdd_off_q$q bash $PWD/$S/run_offline_queue.sh ${SL[$((9 + q))]} $B 3600 $PWD/$S/offline_jobs_d.txt 3 $q | head -1; done
echo 9 > $S/n_queues_e.txt; echo 3 > $S/n_queues_d.txt
echo "run_pd_de_chain rc=0 $(date '+%F %T')"; exit 0
