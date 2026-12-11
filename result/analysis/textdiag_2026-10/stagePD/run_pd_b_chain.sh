#!/usr/bin/env bash
# Stage PD addenda A/B chain (rules: stagePD/PREREGISTRATION.md, addenda A and B). Bounded waits; exit 1 on any failure.
#  1. wait for suite3 (no new failure) and check the amendment-3 pin
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: Flickr N4 seed 42 + PDK flags (5 epochs) -> flags, eval_* columns, no swallowed mid-eval error, distillation and
#     text_code_kl > 0 every epoch, student in the checkpoint and loadable into a worktree-built model
#  4. launch the 15 cells (longest first) over the free GPU slots, spread first, at most two per GPU, 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_b
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_b; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_b/*.cmd $B/cmds_b/
t0=$(date +%s)
until grep -q '^rc=' "$RUNS/pdb_suite3.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 4000 ] && { echo "TIMEOUT waiting for pdb_suite3"; exit 1; }; sleep 30; done
grep '^FAILED' $RUNS/pdb_suite3.log | sed -E 's/ - .*$//' | sort -u > $S/suite3_failed.txt
comm -23 $S/suite3_failed.txt $S/known_sorted.txt > $S/suite3_new_failures.txt
grep -E '[0-9]+ passed' $RUNS/pdb_suite3.log | tail -1 | tee $S/suite3_summary.txt
if [ -s $S/suite3_new_failures.txt ]; then echo "NEW suite failures:"; cat $S/suite3_new_failures.txt; exit 1; fi
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend3.txt || { echo "source changed since the amendment-3 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate3_s42.cmd > $S/gate_b.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate3_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDKsmoke2_s42.cmd > $S/smoke_b.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDKsmoke2_s42+* | head -1)
for kv in "free_router-*anchors" "lambda_plan_distill-*1.0" "free_router_freeze_epoch-*0" "text_code_kl_path-*notext" \
          "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False" "routing_key_source-*packed_residual"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDKsmoke2_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS          # worktree module FIRST: slot_role_probe prepends the main tree to sys.path
assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/"), MS.__file__
rows = list(csv.DictReader(open(sys.argv[1] + "/log.csv")))
d = [float(r["train_loss_plan_distill"]) for r in rows]; t = [float(r["train_loss_text_code_kl"]) for r in rows]
last = rows[-1]
print("smoke rows", len(rows), "distill", d, "text_code_kl", t, "eval mAP@R", last.get("eval_mAP_at_R"), "unique", last.get("eval_unique_code_ratio"))
ok = len(rows) == 5 and all(x > 0 for x in d) and all(x > 0 for x in t)
ok = ok and last.get("eval_mAP_at_R", "") != "" and last.get("eval_unique_code_ratio", "") != ""
sd = torch.load(os.path.join(sys.argv[1], "model_state_dict.pth"), map_location="cpu", weights_only=False)
fk = sorted(k for k in sd if k.startswith("free_router."))
from slot_role_probe import parse_args_txt
args = parse_args_txt(os.path.join(sys.argv[1], "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args)
assert m.free_router is not None, "model rebuilt from args.txt has no student"
res = m.load_state_dict(sd, strict=False)
bad = [k for k in res.missing_keys + res.unexpected_keys if "free_router" in k]
print("free_router keys", fk, "student load problems", bad)
ok = ok and len(fk) == 5 and not bad and torch.equal(m.free_router.queries, sd["free_router.queries"])
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for s in 42 43 44; do cells+=($C/td1_coco_S2cPD1_N44_s$s.cmd); done; for s in 42 43 44; do cells+=($C/td1_coco_S2cPDK_N39_s$s.cmd); done
for s in 42 43 44; do cells+=($C/td1_nus_S2cPD1_N9_s$s.cmd); done; for s in 42 43 44; do cells+=($C/td1_nus_S2cPD1_N4_s$s.cmd); done
for s in 42 43 44; do cells+=($C/td1_flickr_S2cPD1_N4_s$s.cmd); done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 1 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "no free GPU slot for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
nq=${#SL[@]}; [ $nq -gt ${#cells[@]} ] && nq=${#cells[@]}
echo "free slots: ${SL[*]} -> $nq queues for ${#cells[@]} cells"
for q in $(seq 0 $((nq - 1))); do
  mine=(); for i in $(seq $q $nq $(( ${#cells[@]} - 1 ))); do mine+=(${cells[$i]}); done
  $T pdb_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${mine[@]} | head -1
done
echo "$nq" > $S/n_queues_b.txt
echo "run_pd_b_chain rc=0 $(date '+%F %T')"; exit 0
