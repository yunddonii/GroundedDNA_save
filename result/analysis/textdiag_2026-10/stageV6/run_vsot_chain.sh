#!/usr/bin/env bash
# Addendum SOT chain (2026-10-29; from run_vpdt_chain.sh): suite20 must pass (0 new failures, pytest exit code checked; the sandboxed
# mutant battery mutants_sot.json 14/14 ran before) -> pin amend18 (= amend17 file list + models/sparse_ot.py + tests/test_routing_sparse_ot.py)
# -> frozen source snapshot ra_20261029a for the router tools -> gates G1 (unchanged base command reproduces td1_coco_V6c1fK64apG0PS_N44_s42
# epochs 0-1 on every train column) and G2 (SOT 5-epoch smoke; seconds per epoch vs the base reported) -> disk guard -> 3 cells (SOT, seeds
# 42-44) as 3 queues (tmux vsot_q0..2; run_lr_queue.sh deletes each finished cell's best copy) -> n_queues_vsot.txt. Stops at the first failed
# step; every wait is bounded. The post (post_vsot.sh) is separate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; C=$PWD/$V/cmds_sot; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261029a; PL=$B/pruned_best_checkpoints_20261029_sot.txt
t0=$(date +%s)
until grep -q '^rc=' $RUNS/sot_suite20.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT suite20"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/sot_suite20.status || { echo "suite20 failed"; tail -5 $RUNS/sot_suite20.log; exit 1; }
[ ! -s $S/suite20_new_failures.txt ] || { echo "suite20 new failures"; cat $S/suite20_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend18.txt ] || { awk '{print $2}' $V/SOURCE_DIGESTS_amend17.txt; echo models/sparse_ot.py; echo tests/test_routing_sparse_ot.py; } | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend18.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend18.txt || { echo "source changed since the amendment-18 pin"; exit 1; }
cmp -s <(awk '{print $2}' $V/SOURCE_DIGESTS_amend18.txt | sort) <( { awk '{print $2}' $V/SOURCE_DIGESTS_amend17.txt; echo models/sparse_ot.py; echo tests/test_routing_sparse_ot.py; } | sort -u) \
  || { echo "amend18 file list is not amend17 + the new module and test"; exit 1; }
echo "pin amend18: $(wc -l < $V/SOURCE_DIGESTS_amend18.txt) files"
if [ ! -s $SNAP.sha256 ]; then
  mkdir -p $SNAP && rsync -a --prune-empty-dirs --include='*/' --include='*.py' --exclude='*' --exclude='result/' --exclude='cache_eval/' --exclude='dataset/' \
    --exclude='tests/' --exclude='logs/' --exclude='artifacts/' --exclude='baseline/' --exclude='docs/' --exclude='result_diagnostic/' --exclude='__pycache__/' ./ $SNAP/
  ( cd $SNAP && find . -name '*.py' -type f | sort | xargs sha256sum ) > $SNAP.sha256
fi
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py dataloaders.py models/semantic_router.py models/sparse_ot.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs from the pinned tree: $f"; exit 1; }; done
echo "snapshot $SNAP: $(wc -l < $SNAP.sha256) files, matches the pinned tree"
guard() { local fk; fk=$(df -k --output=avail /home | tail -1)
  [ "$fk" -ge $(($1 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < $1 GB; stopping"; exit 1; }
  echo "disk: $((fk / 1024 / 1024)) GB free (guard $1 GB) $(date '+%F %T')"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
guard 26
waitg 2
mkdir -p $B/cmds_sot; cp $C/*.cmd $B/cmds_sot/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64apG0PS_gateSOT1_s42.cmd > $V/gate_vsot_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PSSOT_smoke5_s42.cmd > $V/gate_vsot_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2 cell failed"; exit 1; }
L=$B/td1_coco_V6c1fK64apG0PSSOT_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, math, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
def args(d):
    a = {}
    for l in open(d + "/args.txt").read().splitlines():
        k = l.split("-", 1)[0]
        a[k] = l[len(k):].strip("-") if k else None
    return a
g1, base = rows(runs[("coco", "V6c1fK64apG0PS_gateSOT1", "42")]), rows(runs[("coco", "V6c1fK64apG0PS_N44", "42")])
tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1 unchanged base command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
want = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "free_router": "anchors",
        "routing_key_source": "packed_residual", "patch_value_source": "residual", "routing_space": "adapted", "lambda_wasserstein": "0.05",
        "routing_plan_detach_pool": "False", "routing_sparse_ot_gamma_per_eps": "400.0", "no_routing_adaptive_topp": "True",
        "routing_adaptive_topp": "True", "sinkhorn_lambda_b": "1.0", "sinkhorn_epsilon_final": "0.1", "cibhash_slot_negatives": "none", "cibhash_dynamic_tau_space": "raw", "slot_sequential_residual": "False",
        "route_global_text": "False"}
d = runs[("coco", "V6c1fK64apG0PSSOT_smoke5", "42")]; a = args(d); r = rows(d)
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
nonfin = [(e, k) for e, x in r.items() for k, v in x.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
c0, b0 = float(r[0]["train_loss"]), float(base[0]["train_loss"])
acted = abs(c0 - b0) > 1e-5
ev = r.get(4, {}).get("eval_mAP_at_R", "")
good = not bad and not nonfin and acted and ev not in ("", None) and max(r) >= 4
print(f"G2 SOT smoke: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; epoch-0 train_loss {c0:.5f} vs base {b0:.5f} "
      f"(different required: {acted}); eval e004 mAP@R {ev} -> {good}")
import os
spe = lambda dd, n: (os.path.getmtime(dd + "/log.csv") - os.path.getmtime(dd + "/args.txt")) / n
dg1 = runs[("coco", "V6c1fK64apG0PS_gateSOT1", "42")]
print(f"G2 wall seconds per epoch (args.txt -> last log.csv write; reported, not a gate): SOT smoke {spe(d, len(r)):.0f} over {len(r)} epochs; "
      f"base G1 {spe(dg1, len(g1)):.0f} over {len(g1)} epochs")
sys.exit(0 if (not diff and good) else 1)
PYEOF
echo "gates passed $(date '+%F %T')"
guard 22
waitg 3
for i in 0 1 2; do s=$((42 + i)); f=$C/td1_coco_V6c1fK64apG0PSSOT_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vsot_q$i env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $f | head -1; done
echo 3 > $V/n_queues_vsot.txt
echo "launched 3 SOT cells $(date '+%F %T')"
