#!/usr/bin/env bash
# Addendum V chain (2026-10-22): COCO C1 / C2 full generation done -> merge -> two v6 caches (PC1-PC6) + per-slot whitening (pooled check) ->
# commands -> scorer check pc_scorers_v6o -> gates G1 (OFF smoke on the C1 cache = td1_coco_S2cK64G0OFF_N44_s42 epochs 0-1) and G2 (C1 5-epoch
# ON smoke) -> 6 cells (tmux vc_q0..vc_q5, one per GPU) -> n_queues_vc.txt. Stops at the first failed step; every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_coco; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; CD=/home/yschoi/gdna_cache_dense
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
for a in c1 c2; do for g in 0 1 2 3 4 5; do j=v6f_${a}_$g
  until grep -q '^rc=' $RUNS/$j.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "TIMEOUT $j"; exit 1; }; sleep 30; done
  grep -q '^rc=0' $RUNS/$j.status || { echo "$j rc != 0"; exit 1; }
done; done
for r in r3a r3b; do
  cat $V/full/mscoco_axes_v6${r}_full.shard{0,1,2,3,4,5}of6.jsonl > $V/full/mscoco_axes_v6${r}_full.jsonl
  env -u PYTHONPATH $PY - "$V/full/mscoco_axes_v6${r}_full.jsonl" "$CD/mscoco_clip_tokens_s1/image_ids.json" <<'EOF' || exit 1
import json, sys
rows = {}; bad = 0; shas = set()
for l in open(sys.argv[1]):
    r = json.loads(l); rows[r["image_id"]] = r; bad += "_problems" in r; shas.add(r["prompt_sha256"][:8])
ids = json.load(open(sys.argv[2]))
ok = len(rows) == 10000 and set(ids) == set(rows) and len(shas) == 1
print(f"{sys.argv[1].split('/')[-1]}: rows {len(rows)}, covers all ids {set(ids) == set(rows)}, still failing {bad}, prompts {shas}")
sys.exit(0 if ok else 1)
EOF
done
for a in c1:r3a:C_other_object c2:r3b:C_used_object; do IFS=: read -r arm rev field <<< "$a"; dst=$CD/mscoco_clip_tokens_s1_v6$arm
  if [ ! -d $dst ]; then
    env -u PYTHONPATH CUDA_VISIBLE_DEVICES=0 GDNA_NUM_SEMANTIC_PARTS=5 timeout 3600 $PY $V/build_v6_cache.py --dataset mscoco --captions $V/full/mscoco_axes_v6${rev}_full.jsonl \
      --fields C_primary_object,$field,C_action,C_scene_type --version axes_v6$rev --suffix _v6$arm > $V/build_cache_v6$arm.log 2>&1 || { echo "cache $arm failed"; tail -5 $V/build_cache_v6$arm.log; exit 1; }
  fi
  grep -q '"pass": true' $V/build_cache_v6$arm.log || { echo "cache $arm positive controls not passed"; exit 1; }
  [ -s $dst/text_whiten_v6${arm}_perSlot_optTrain.npz ] || env -u PYTHONPATH OMP_NUM_THREADS=16 timeout 1800 $PY $V/build_per_slot_whiten.py --cache_dir $dst \
      --out $dst/text_whiten_v6${arm}_perSlot_optTrain.npz --check_pooled $dst/text_whiten_v6${arm}_optTrain_localOnly.npz > $V/build_perslot_v6$arm.log 2>&1 || { echo "per-slot whitening $arm failed"; exit 1; }
  echo "cache $arm: $(grep -o '"has_text": [0-9]*' $V/build_cache_v6$arm.log | head -1); per-slot npz ok"
done
env -u PYTHONPATH $PY $V/make_cmds_coco_v6.py || { echo "commands failed"; exit 1; }
until grep -q '^rc=' $RUNS/v6o_pcscore.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT scorer check"; exit 1; }; sleep 30; done
grep -q "ALL SCORER CHECKS PASS" $RUNS/v6o_pcscore.log || { echo "COCO scorer check failed"; tail -8 $RUNS/v6o_pcscore.log; exit 1; }
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend11.txt || { echo "trainer source changed since the amendment-11 pin"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_coco; cp $C/*.cmd $B/cmds_coco/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1K64G0OFF_smoke_s42.cmd > $V/gate_vc_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1K64apG0PS_smoke5_s42.cmd > $V/gate_vc_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2 cell failed"; exit 1; }
L=$B/td1_coco_V6c1K64apG0PS_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'EOF' || exit 1
import csv, sys
B = sys.argv[1]
new = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
old = {tuple(l.split()[:3]): l.split()[3] for l in open("/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
g1, ref = rows(new[("coco", "V6c1K64G0OFF_smoke", "42")]), rows(old[("coco", "S2cK64G0OFF_N44", "42")])
tr = [k for k in ref[0] if k.startswith("train_")]
diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != ref[e][k]]
print(f"G1 COCO OFF smoke on the C1 cache reproduces td1_coco_S2cK64G0OFF_N44_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
d2 = new[("coco", "V6c1K64apG0PS_smoke5", "42")]; sm = rows(d2); at = open(d2 + "/args.txt").read().splitlines()
flag = [l for l in at if l.startswith("text_whiten_per_slot-")]; ac = [l for l in at if l.startswith("axis_center-")]
ok2 = 4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and flag and flag[0].endswith("True") and ac and ac[0].endswith("none") and "mscoco_clip_tokens_s1_v6c1" in open(d2 + "/args.txt").read()
print(f"G2 C1 smoke: eval_mAP_at_R e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {flag}; {ac} -> {bool(ok2)}")
sys.exit(0 if (not diff and ok2) else 1)
EOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
CELLS=(td1_coco_V6c1K64apG0PS_N44_s42 td1_coco_V6c1K64apG0PS_N44_s43 td1_coco_V6c1K64apG0PS_N44_s44
       td1_coco_V6c2K64apG0PS_N44_s42 td1_coco_V6c2K64apG0PS_N44_s43 td1_coco_V6c2K64apG0PS_N44_s44)
for i in 0 1 2 3 4 5; do [ -s $C/${CELLS[$i]}.cmd ] || { echo "missing ${CELLS[$i]}"; exit 1; }
  $T vc_q$i bash $Q ${G[$i]} $B 10800 $C/${CELLS[$i]}.cmd | head -1; done
echo 6 > $V/n_queues_vc.txt
echo "launched 6 COCO cells $(date '+%F %T')"
