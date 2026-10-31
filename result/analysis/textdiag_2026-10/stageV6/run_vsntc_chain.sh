#!/usr/bin/env bash
# Addenda SN / TC chain (2026-10-28; from run_vab_chain.sh + run_vtv_chain.sh): suite18 must pass (0 new failures; the sandboxed
# mutant battery 8/8 ran before) -> pin amend16 (= amend15 file list + the new test file) -> frozen source snapshot ra_20261028b for the
# router tools -> gates G1 (unchanged base command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 epochs 0-1 on every train column), G2n (NEG
# 5-epoch smoke) and G2t (TC 5-epoch smoke) -> disk guard -> 6 cells (NEG and TC, seeds 42-44) as 6 queues of 1 (tmux vsntc_q0..5;
# run_lr_queue.sh deletes each finished cell's best copy) -> n_queues_vsntc.txt. Stops at the first failed step; every wait is bounded.
# The post (post_vsntc.sh) is separate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; C=$PWD/$V/cmds_sntc; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261028b; PL=$B/pruned_best_checkpoints_20261028_sntc.txt
t0=$(date +%s)
until grep -q '^rc=' $RUNS/sntc_suite18.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT suite18"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/sntc_suite18.status || { echo "suite18 failed"; tail -5 $RUNS/sntc_suite18.log; exit 1; }
[ ! -s $S/suite18_new_failures.txt ] || { echo "suite18 new failures"; cat $S/suite18_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend16.txt ] || { awk '{print $2}' $V/SOURCE_DIGESTS_amend15.txt; echo tests/test_cibhash_slot_negatives_centered_tau.py; } | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend16.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend16.txt || { echo "source changed since the amendment-16 pin"; exit 1; }
cmp -s <(awk '{print $2}' $V/SOURCE_DIGESTS_amend16.txt | sort) <( { awk '{print $2}' $V/SOURCE_DIGESTS_amend15.txt; echo tests/test_cibhash_slot_negatives_centered_tau.py; } | sort -u) \
  || { echo "amend16 file list is not amend15 + the new test"; exit 1; }
echo "pin amend16: $(wc -l < $V/SOURCE_DIGESTS_amend16.txt) files"
if [ ! -s $SNAP.sha256 ]; then
  mkdir -p $SNAP && rsync -a --prune-empty-dirs --include='*/' --include='*.py' --exclude='*' --exclude='result/' --exclude='cache_eval/' --exclude='dataset/' \
    --exclude='tests/' --exclude='logs/' --exclude='artifacts/' --exclude='baseline/' --exclude='docs/' --exclude='result_diagnostic/' --exclude='__pycache__/' ./ $SNAP/
  ( cd $SNAP && find . -name '*.py' -type f | sort | xargs sha256sum ) > $SNAP.sha256
fi
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py dataloaders.py models/semantic_router.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs from the pinned tree: $f"; exit 1; }; done
echo "snapshot $SNAP: $(wc -l < $SNAP.sha256) files, matches the pinned tree"
guard() { local fk; fk=$(df -k --output=avail /home | tail -1)
  [ "$fk" -ge $(($1 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < $1 GB; stopping"; exit 1; }
  echo "disk: $((fk / 1024 / 1024)) GB free (guard $1 GB) $(date '+%F %T')"; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
waitg() { local t; t=$(date +%s); mapfile -t G < <(freeg)
  until [ ${#G[@]} -ge $1 ]; do [ $(( $(date +%s) - t )) -gt 7200 ] && { echo "$1 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done; }
guard 32
waitg 3
mkdir -p $B/cmds_sntc; cp $C/*.cmd $B/cmds_sntc/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64apG0PS_gateSN1_s42.cmd > $V/gate_vsntc_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PSNEG_smoke5_s42.cmd > $V/gate_vsntc_g2n.log 2>&1 & p2=$!
bash $Q ${G[2]} $B 3600 $C/td1_coco_V6c1fK64apG0PSTC_smoke5_s42.cmd > $V/gate_vsntc_g2t.log 2>&1 & p3=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2n cell failed"; exit 1; }; wait $p3 || { echo "G2t cell failed"; exit 1; }
for arm in V6c1fK64apG0PSNEG V6c1fK64apG0PSTC; do
  L=$B/td1_coco_${arm}_smoke5_s42.log
  grep -q "skipped due to error" $L && { echo "G2 $arm: a mid-eval was skipped due to an error"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2 $arm: no epoch-4 checkpoint line"; exit 1; }
done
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
g1, base = rows(runs[("coco", "V6c1fK64apG0PS_gateSN1", "42")]), rows(runs[("coco", "V6c1fK64apG0PS_N44", "42")])
tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1 unchanged base command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
inv = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "free_router": "anchors",
       "routing_key_source": "packed_residual", "patch_value_source": "residual", "routing_space": "adapted", "cibhash_ntxent_source": "visual_token",
       "cibhash_dynamic_tau": "True", "lambda_cibhash_ntxent": "1.5", "text_whiten_per_slot": "True"}
ok = not diff
for arm, want, other in (("V6c1fK64apG0PSNEG", {"cibhash_slot_negatives": "local", "cibhash_dynamic_tau_space": "raw"}, "gt"),
                         ("V6c1fK64apG0PSTC", {"cibhash_slot_negatives": "none", "cibhash_dynamic_tau_space": "centered"}, "ne")):
    d = runs[("coco", f"{arm}_smoke5", "42")]; a = args(d); r = rows(d)
    bad = {k: (a.get(k), v) for k, v in {**inv, **want}.items() if a.get(k) != v}
    nonfin = [(e, k) for e, x in r.items() for k, v in x.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    c0, b0 = float(r[0]["train_loss_cibhash_ntxent"]), float(base[0]["train_loss_cibhash_ntxent"])
    acted = (c0 > b0 + 1e-3) if other == "gt" else (abs(c0 - b0) > 1e-3)
    ev = r.get(4, {}).get("eval_mAP_at_R", "")
    good = not bad and not nonfin and acted and ev not in ("", None) and max(r) >= 4
    print(f"G2 {arm}: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; epoch-0 cibhash loss {c0:.4f} vs base {b0:.4f} "
          f"({'larger' if other == 'gt' else 'different'} required: {acted}); eval e004 mAP@R {ev} -> {good}")
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
echo "gates passed $(date '+%F %T')"
guard 28
waitg 6
QS=(td1_coco_V6c1fK64apG0PSNEG_N44_s42 td1_coco_V6c1fK64apG0PSTC_N44_s42 td1_coco_V6c1fK64apG0PSNEG_N44_s43
    td1_coco_V6c1fK64apG0PSTC_N44_s43 td1_coco_V6c1fK64apG0PSNEG_N44_s44 td1_coco_V6c1fK64apG0PSTC_N44_s44)
for i in 0 1 2 3 4 5; do
  [ -s $C/${QS[$i]}.cmd ] || { echo "missing ${QS[$i]}"; exit 1; }
  $T vsntc_q$i env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $C/${QS[$i]}.cmd | head -1
done
echo 6 > $V/n_queues_vsntc.txt
echo "launched 6 COCO cells (NEG x 3, TC x 3) $(date '+%F %T')"
