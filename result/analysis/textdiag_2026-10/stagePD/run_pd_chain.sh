#!/usr/bin/env bash
# Stage PD chain (rules: stagePD/PREREGISTRATION.md). Bounded waits; exit 1 on any failure.
#  1. wait for the full suite (tmux pd_suite); refuse any FAILED test not in stagePD/known_failures.txt
#  2. source digests unchanged since the pin
#  3. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  4. smoke: S2c + PD flags, freeze at 1, stop at 2 -> args.txt flags, distillation on at epoch 0 and off at epoch 1,
#     agreement in [0, 1], the stage-2 line, checkpoint holds free_router.* and loads strictly
#  5. launch the 6 cells over the free GPU slots (at most two experiments per GPU), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds; cp $S/PREREGISTRATION.md $S/SOURCE_DIGESTS.txt $S/known_failures.txt $S/mutants_pd.json $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds/*.cmd $B/cmds/
t0=$(date +%s)
until grep -q '^rc=' "$RUNS/pd_suite.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 4000 ] && { echo "TIMEOUT waiting for pd_suite"; exit 1; }; sleep 30; done
grep '^FAILED' $RUNS/pd_suite.log | sed -E 's/ - .*$//' | sort -u > $S/suite_failed.txt; sort -u $S/known_failures.txt > $S/known_sorted.txt
comm -23 $S/suite_failed.txt $S/known_sorted.txt > $S/suite_new_failures.txt
grep -E '[0-9]+ passed' $RUNS/pd_suite.log | tail -1 | tee $S/suite_summary.txt
if [ -s $S/suite_new_failures.txt ]; then echo "NEW suite failures:"; cat $S/suite_new_failures.txt; exit 1; fi
grep -q "test_free_router" $RUNS/pd_suite.log && { echo "a free-router test failed"; exit 1; }
echo "suite: no new failure ($(wc -l < $S/suite_failed.txt) known failures seen)"
sha256sum -c --quiet $S/SOURCE_DIGESTS.txt || { echo "source changed since the pin"; exit 1; }
# free slots, spread first: every GPU's first free slot, then the second ones (fixed 2026-10-13 after the PD launch,
# which listed 0 0 1 1 2 2 and doubled up GPUs 0-2 while 3-5 stayed idle)
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate_s42.cmd > $S/gate.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_coco_PDsmoke_s42.cmd > $S/smoke.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_coco_PDsmoke_s42+* | head -1)
for kv in "free_router-*anchors" "lambda_plan_distill-*1.0" "free_router_freeze_epoch-*1" \
          "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False" "routing_key_source-*packed_residual"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "\[free-router\] epoch 1: stage 2" $B/td1_coco_PDsmoke_s42.log || { echo "smoke: no stage-2 line"; exit 1; }
# (added after the PD cells, amendment 2) the trainer swallows mid-eval errors: refuse any and require eval columns
grep -q "skipped due to error" $B/td1_coco_PDsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS          # worktree module FIRST: slot_role_probe prepends the main tree to sys.path
assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/"), MS.__file__
rows = list(csv.DictReader(open(sys.argv[1] + "/log.csv")))       # --stop_after_epoch 2 trains epochs 0, 1, 2
d = [float(r["train_loss_plan_distill"]) for r in rows]
a0 = float(rows[0]["train_free_plan_agree"])
print("smoke rows", len(rows), "distill per epoch", d, "agree e0", a0)
ok = len(rows) == 3 and d[0] > 0 and d[1] == 0 and d[2] == 0 and 0.0 <= a0 <= 1.0
ok = ok and rows[-1].get("eval_mAP_at_R", "") != "" and rows[-1].get("eval_unique_code_ratio", "") != ""   # mid-eval ran
sd = torch.load(os.path.join(sys.argv[1], "model_state_dict.pth"), map_location="cpu", weights_only=False)
fk = [k for k in sd if k.startswith("free_router.")]
print("free_router keys", fk)
from slot_role_probe import parse_args_txt
args = parse_args_txt(os.path.join(sys.argv[1], "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args)
assert m.free_router is not None, "model rebuilt from args.txt has no student"
res = m.load_state_dict(sd, strict=False)
print("missing", [k for k in res.missing_keys if "free_router" in k], "unexpected", [k for k in res.unexpected_keys if "free_router" in k])
ok = ok and len(fk) == 5 and not any("free_router" in k for k in res.missing_keys + res.unexpected_keys)
ok = ok and torch.equal(m.free_router.queries, sd["free_router.queries"])
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for arm in PD1 PD2; do for s in 42 43 44; do cells+=($C/td1_coco_S2c${arm}_N39_s${s}.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 1 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "no free GPU slot for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
nq=${#SL[@]}; [ $nq -gt 6 ] && nq=6
echo "free slots: ${SL[*]} -> $nq queues for ${#cells[@]} cells"
for q in $(seq 0 $((nq - 1))); do
  mine=(); for i in $(seq $q $nq 5); do mine+=(${cells[$i]}); done
  $T pd_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${mine[@]} | head -1
done
echo "$nq" > $S/n_queues.txt
echo "run_pd_chain rc=0 $(date '+%F %T')"; exit 0
