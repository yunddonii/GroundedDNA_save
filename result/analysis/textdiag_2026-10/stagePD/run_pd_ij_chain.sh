#!/usr/bin/env bash
# Stage PD addenda I/J chain (K64ap, K64b, K64mb). Bounded waits; exit 1 on any failure.
#  1. suite6 record (no new failure vs the known list), mutants all killed, the amendment-6 pin unchanged
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: Flickr N4 seed 42 + K64 + PD1m + anchor term + bijection + freeze 2 + epoch ckpts
#  4. launch the 9 cells on free GPU slots (at most 2 per GPU), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_ij
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_ij; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_ij/*.cmd $B/cmds_ij/
[ -s $S/suite6_summary.txt ] && [ ! -s $S/suite6_new_failures.txt ] || { echo "suite6 record missing or had new failures"; exit 1; }
grep -q 'source_unchanged_rc=0' $RUNS/pd_suite6.log || { echo "suite6: source changed during the suite"; exit 1; }
$PY -c "import json,sys; r=json.load(open('$S/mutants_pd.json')); sys.exit(0 if (r['n']==34 and r['n_killed']==34 and r['restored_copy_passes'] and r['worktree_untouched']) else 1)" || { echo "mutants: not 34/34 killed"; exit 1; }
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend6.txt || { echo "source changed since the amendment-6 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate8_s42.cmd > $S/gate_ij.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate8_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDIJsmoke_s42.cmd > $S/smoke_ij.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDIJsmoke_s42+* | head -1)
for kv in "free_router-*anchors" "plan_distill_target-*postmask" "lambda_anchor_distill-*1.0" "lambda_codeword_codon_sinkhorn-*0.1" \
          "free_router_freeze_epoch-*2" "epoch_checkpoint_every-*5" "codebook_size-*64" "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDIJsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDIJsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
grep -q "\[free-router\] epoch 2: stage 2" $B/td1_flickr_PDIJsmoke_s42.log || { echo "smoke: no stage-2 line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
rd = sys.argv[1]; rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
f = lambda k: [float(r[k]) for r in rows]
d, an, cs, bj = f("train_loss_plan_distill"), f("train_loss_anchor_distill"), f("train_free_anchor_cos"), f("train_loss_codeword_codon_sinkhorn")
print("smoke rows", len(rows), "distill", d, "anchor", an, "anchor_cos", cs, "bijection", bj, "eval mAP@R", last.get("eval_mAP_at_R"))
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != ""
ok = ok and all(x > 0 for x in d[:2]) and all(x == 0 for x in d[2:]) and all(x > 0 for x in an[:2]) and all(x == 0 for x in an[2:])
# the logger divides batch sums by the dataset size (one batch is dropped), so every logged column carries the same factor s:
# loss + cos = s on both pre-freeze epochs, s in (0.98, 1]
sc = [an[i] + cs[i] for i in range(2)]; print("anchor loss + cos per epoch (logger factor):", sc)
ok = ok and abs(sc[0] - sc[1]) < 1e-6 and 0.98 < sc[0] <= 1.0 and all(x > 0 for x in bj)
e = os.path.join(rd, "epoch_ckpt", "e004"); ok = ok and os.path.exists(os.path.join(e, "model_state_dict.pth.runtime.json"))
sd = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(sd, strict=False)
k64 = sd["quantizer.codebooks"].shape[1] == 64; print("codebook K", tuple(sd["quantizer.codebooks"].shape), "ok so far", ok)
ok = ok and m.free_router is not None and not any("free_router" in k for k in res.missing_keys + res.unexpected_keys) and k64
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for arm in K64ap K64b K64mb; do for s in 42 43 44; do cells+=($C/td1_coco_S2c${arm}_N44_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 9 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 9 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 8); do $T pdij_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 9 > $S/n_queues_ij.txt
echo "run_pd_ij_chain rc=0 $(date '+%F %T')"; exit 0
