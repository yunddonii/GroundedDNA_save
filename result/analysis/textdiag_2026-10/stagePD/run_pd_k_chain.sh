#!/usr/bin/env bash
# Stage PD addendum K chain (on K64ap: G0, PS, TR, TRG0). Bounded waits; exit 1 on any failure.
#  1. suite7 record (no new failure vs the known list), mutants 45/45 killed, the amendment-7 pin unchanged
#  2. gate: S1v Flickr seed-42 command unchanged -> log.csv byte-identical to td1_flickr_S1v_N4_s42
#  3. smoke: Flickr N4 seed 42 + K64 + PD1m + anchor term + tree codon head + global codeword removed + epoch ckpts
#  4. launch the 12 cells on free GPU slots (at most 2 per GPU), 10,800 s per cell
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_k
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; Q=$TD/stageL/run_queue_main.sh; R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
mkdir -p $B/cmds_k; cp $S/PREREGISTRATION.md $S/*.py $S/*.sh $B/ 2>/dev/null; cp $S/cmds_k/*.cmd $B/cmds_k/
[ -s $S/suite7b_summary.txt ] && [ ! -s $S/suite7b_new_failures.txt ] || { echo "suite7b record missing or had new failures"; exit 1; }
grep -q 'source_unchanged_rc=0' $RUNS/pd_suite7b.log || { echo "suite7b: source changed during the suite"; exit 1; }
$PY -c "import json,sys; r=json.load(open('$S/mutants_pd.json')); sys.exit(0 if (r['n']==45 and r['n_killed']==45 and r['restored_copy_passes'] and r['worktree_untouched']) else 1)" || { echo "mutants: not 45/45 killed"; exit 1; }
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend7.txt || { echo "source changed since the amendment-7 pin"; exit 1; }
slots() { local a=() b=() g u k; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  if [ "$k" -eq 0 ]; then a+=($g); b+=($g); elif [ "$k" -eq 1 ]; then b+=($g); fi; done
  for g in "${a[@]}"; do echo $g; done; for g in "${b[@]}"; do echo $g; done; }
pick_gpu() { slots | head -1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the gate"; exit 1; }
bash $Q $g $B 2400 $C/td1_flickr_PDgate9_s42.cmd > $S/gate_k.log 2>&1 || { echo "gate cell failed"; exit 1; }
gd=$(ls -d $R/*_td1_flickr_PDgate9_s42+* | head -1); rd=$(ls -d $R/*_td1_flickr_S1v_N4_s42+* | head -1)
cmp "$gd/log.csv" "$rd/log.csv" && echo "gate: log.csv byte-identical to td1_flickr_S1v_N4_s42" || { echo "gate: log.csv DIFFERS"; exit 1; }
g=$(pick_gpu); [ -n "$g" ] || { echo "no GPU for the smoke"; exit 1; }
bash $Q $g $B 1800 $C/td1_flickr_PDKHsmoke_s42.cmd > $S/smoke_k.log 2>&1 || { echo "smoke cell failed"; exit 1; }
sd=$(ls -d $R/*_td1_flickr_PDKHsmoke_s42+* | head -1)
for kv in "free_router-*anchors" "plan_distill_target-*postmask" "lambda_anchor_distill-*1.0" "codon_head_structure-*tree" \
          "disable_global_gate-*True" "epoch_checkpoint_every-*5" "codebook_size-*64" "hash_target_mode-*siglip_cos" "use_gumbel_softmax-*False"; do
  grep -qE "^${kv}$" $sd/args.txt || { echo "smoke args.txt missing $kv"; exit 1; }; done
grep -q "skipped due to error" $B/td1_flickr_PDKHsmoke_s42.log && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/td1_flickr_PDKHsmoke_s42.log || { echo "smoke: no epoch-checkpoint line"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 $PY - "$sd" <<'PYEOF' || exit 1
import csv, os, sys, torch
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
import model_siglip2 as MS; assert MS.__file__.startswith("/home/yschoi/gdna_textdiag/")
from slot_role_probe import parse_args_txt
rd = sys.argv[1]; rows = list(csv.DictReader(open(rd + "/log.csv"))); last = rows[-1]
f = lambda k: [float(r[k]) for r in rows]
d, an, cj = f("train_loss_plan_distill"), f("train_loss_anchor_distill"), f("train_loss_codon_joint")
print("smoke rows", len(rows), "distill", d, "anchor", an, "codon_joint", cj, "eval mAP@R", last.get("eval_mAP_at_R"))
ok = len(rows) == 5 and last.get("eval_mAP_at_R", "") != "" and all(x > 0 for x in d) and all(x > 0 for x in an) and all(x > 0 for x in cj)
e = os.path.join(rd, "epoch_ckpt", "e004"); ok = ok and os.path.exists(os.path.join(e, "model_state_dict.pth.runtime.json"))
sd = torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False)
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(sd, strict=False)
k64 = sd["quantizer.codebooks"].shape[1] == 64
w2 = sd["codon_heads.1.pos2_w"]; moved = not torch.allclose(w2[0], w2[5])        # prefix classifiers diverged from the shared copy
print("codebook K", tuple(sd["quantizer.codebooks"].shape), "pos2_w", tuple(w2.shape), "prefix classifiers diverged", moved,
      "structure", m.codon_head_structure, "gate disabled", m.disable_global_gate, "ok so far", ok)
ok = ok and m.free_router is not None and not any(("free_router" in k or ".pos1_" in k or ".pos2_" in k) for k in res.missing_keys + res.unexpected_keys)
ok = ok and k64 and moved and m.codon_head_structure == "tree" and m.disable_global_gate and tuple(w2.shape)[0] == 16
sys.exit(0 if ok else 1)
PYEOF
echo "gate + smoke pass $(date '+%F %T')"
cells=(); for arm in K64apG0 K64apPS K64apTR K64apTRG0; do for s in 42 43 44; do cells+=($C/td1_coco_S2c${arm}_N44_s$s.cmd); done; done
t1=$(date +%s); mapfile -t SL < <(slots)
until [ ${#SL[@]} -ge 12 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "fewer than 12 free GPU slots for 2 h"; exit 1; }; sleep 60; mapfile -t SL < <(slots); done
echo "free slots: ${SL[*]}"
for q in $(seq 0 11); do $T pdk_q$q bash $PWD/$Q ${SL[$q]} $B 10800 ${cells[$q]} | head -1; done
echo 12 > $S/n_queues_k.txt
echo "run_pd_k_chain rc=0 $(date '+%F %T')"; exit 0
