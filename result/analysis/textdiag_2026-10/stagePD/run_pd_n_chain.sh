#!/usr/bin/env bash
# Stage PD addendum N, part C chain (axis-permutation control). Bounded waits; exit 1 on any failure.
#  1. suite8 record (no new failure vs the known list), source unchanged during it, mutants 51/51, the amendment-8 pin unchanged
#  2. smoke: Flickr N4 seed 42 K64 + PD1m + anchor + G0 + --text_slot_permutation 1,2,3,0 + epoch ckpts
#  3. launch the 6 cells on free GPU slots, 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_n
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_n; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_n/*.cmd $B/cmds_n/
[ -s $S/suite8_summary.txt ] && [ ! -s $S/suite8_new_failures.txt ] || { echo "suite8 record missing or had new failures"; exit 1; }
grep -q 'source_unchanged_rc=0' $RUNS/pd_suite8.log || { echo "suite8: source changed during the suite"; exit 1; }
$PY -c "import json,sys; r=json.load(open('$S/mutants_pd.json')); sys.exit(0 if (r['n']==51 and r['n_killed']==51 and r['restored_copy_passes'] and r['worktree_untouched']) else 1)" || { echo "mutants: not 51/51 killed"; exit 1; }
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt || { echo "source changed since the amendment-8 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
g=$(slots | head -1); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDNsmoke_s42.cmd > $S/smoke_n.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDNsmoke_s42+* | head -1)
for kv in "text_slot_permutation-*1,2,3,0" "disable_global_gate-*True" "free_router-*anchors" "lambda_anchor_distill-*1.0" "epoch_checkpoint_every-*5" \
          "codebook_size-*64" "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDNsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDNsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
rd = sys.argv[1]; rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
an = [float(r["train_loss_anchor_distill"]) for r in rows]
print("smoke rows", len(rows), "eval mAP@R", last.get("eval_mAP_at_R"), "anchor", an)
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != "" and all(x > 0 for x in an)
ok = ok and os.path.exists(os.path.join(rd, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json"))
sd = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(sd, strict=False)
print("perm", m.text_slot_perm, "gate disabled", m.disable_global_gate, "ok so far", ok)
ok = ok and m.text_slot_perm == [1, 2, 3, 0] and m.disable_global_gate and m.free_router is not None and not res.missing_keys
sys.exit(0 if ok else 1)
PYEOF
echo "smoke pass $(date '+%F %T')"
cells=(); for c in coco_S2cK64apG0P_N44 nus_S2cK64apG0P_N9; do for s in 42 43 44; do cells+=($C/td1_${c}_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 6 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 6 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 5); do $T pdn_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 6 > $S/n_queues_n.txt
echo "run_pd_n_chain rc=0 $(date '+%F %T')"; exit 0
