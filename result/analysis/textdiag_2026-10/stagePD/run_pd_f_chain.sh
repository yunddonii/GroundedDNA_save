#!/usr/bin/env bash
# Stage PD addendum F chain (short stage 2 with the PD1m student). Bounded waits; exit 1 on any failure.
#  1. suite5 record on this tree (no new failure) and the amendment-5 pin unchanged (no source change since)
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: Flickr N4 seed 42 + PD1m + freeze 2 + epoch ckpts -> flags, eval columns, stage-2 line, distillation 0 after the freeze,
#     epoch_ckpt/e004 present, student loads
#  4. launch the 6 cells (one per GPU slot, spread first), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_f
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_f; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_f/*.cmd $B/cmds_f/
[ -s $S/suite5_summary.txt ] && [ ! -s $S/suite5_new_failures.txt ] || { echo "suite5 record missing or had new failures"; exit 1; }
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend5.txt || { echo "source changed since the amendment-5 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate6_s42.cmd > $S/gate_f.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate6_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDFsmoke_s42.cmd > $S/smoke_f.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDFsmoke_s42+* | head -1)
for kv in "free_router-*anchors" "plan_distill_target-*postmask" "epoch_checkpoint_every-*5" "free_router_freeze_epoch-*2" "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDFsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDFsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
grep -q "\[free-router\] epoch 2: stage 2" $B/td1_flickr_PDFsmoke_s42.log || { echo "smoke: no stage-2 line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, json, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
rd = sys.argv[1]; rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
d = [float(r["train_loss_plan_distill"]) for r in rows]
print("smoke rows", len(rows), "distill", d, "eval mAP@R", last.get("eval_mAP_at_R"))
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != "" and d[0] > 0 and d[1] > 0 and d[2] == 0 and d[3] == 0 and d[4] == 0
e = os.path.join(rd, "epoch_ckpt", "e004"); ok = ok and os.path.exists(os.path.join(e, "model_state_dict.pth.runtime.json"))
sd = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
from slot_role_probe import parse_args_txt
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(sd, strict=False)
ok = ok and m.free_router is not None and not any("free_router" in k for k in res.missing_keys + res.unexpected_keys)
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for fe in 35 40; do for s in 42 43 44; do cells+=($C/td1_coco_S2cPD2s${fe}_N44_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 6 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 6 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 5); do $T pdf_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 6 > $S/n_queues_f.txt
echo "run_pd_f_chain rc=0 $(date '+%F %T')"; exit 0
