#!/usr/bin/env bash
# Stage PD addendum L chain (matched text-OFF, NUS, COCO N39). Bounded waits; exit 1 on any failure.
#  1. the amendment-7 pin unchanged (no source change since suite7b / mutants 45/45 / gate PDgate9)
#  2. smoke: Flickr N4 seed 42 K64G0OFF (S2c + K64 + G0 + --disable_text_supervision + epoch ckpts)
#  3. launch the 12 cells on free GPU slots (at most 2 per GPU), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_l
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_l; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_l/*.cmd $B/cmds_l/
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend7.txt || { echo "source changed since the amendment-7 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDLoffsmoke_s42.cmd > $S/smoke_l.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDLoffsmoke_s42+* | head -1)
for kv in "disable_text_supervision-*True" "disable_global_gate-*True" "free_router-*none" "epoch_checkpoint_every-*5" "codebook_size-*64" \
          "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDLoffsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDLoffsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
rd = sys.argv[1]; rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
print("smoke rows", len(rows), "eval mAP@R", last.get("eval_mAP_at_R"), "unique", last.get("eval_unique_code_ratio"),
      "text_hash_ntxent", [r.get("train_loss_text_hash_ntxent_add") for r in rows])
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != ""
ok = ok and os.path.exists(os.path.join(rd, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json"))
sd = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(sd, strict=False)
print("codebook K", tuple(sd["quantizer.codebooks"].shape), "gate disabled", m.disable_global_gate, "free_router", m.free_router, "ok so far", ok)
ok = ok and sd["quantizer.codebooks"].shape[1] == 64 and m.disable_global_gate and m.free_router is None and not any("backbone." not in k for k in res.missing_keys)
sys.exit(0 if ok else 1)
PYEOF
echo "smoke pass $(date '+%F %T')"
cells=(); for c in coco_S2cK64G0OFF_N44 nus_S2cK64apG0_N9 nus_S2cK64G0OFF_N9 coco_S2cK64apG0_N39; do for s in 42 43 44; do cells+=($C/td1_${c}_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 12 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 12 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 11); do $T pdl_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 12 > $S/n_queues_l.txt
echo "run_pd_l_chain rc=0 $(date '+%F %T')"; exit 0
