#!/usr/bin/env bash
# Addenda PDS + PDN chain (2026-10-29; from run_vpdt_chain.sh): suite21 must pass (0 new failures, pytest exit code checked; the sandboxed
# mutant battery mutants_pds.json 4/4 ran before) -> pin amend19 (= amend18 file list + tests/test_plan_detach_with_selective_distill.py; no
# model/loss/trainer change) -> the frozen snapshot ra_20261029a (= pin amend18 sources) must still match the tree -> four gates on four free
# GPUs: G1 / G1N (the unchanged COCO / NUS base command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 / td1_nus_V6fK64apG0PS_N9_s42 epochs 0-1
# on every train column) and G2 / G2N (PDS / PDN 5-epoch smokes) -> gate and smoke weights deleted (recorded) -> disk guard -> 6 cells
# (PDS COCO s42-44 as tmux vpds_q0..2, PDN NUS s42-44 as tmux vpdn_q0..2; run_lr_queue.sh deletes each finished cell's best copy)
# -> n_queues_vpds.txt / n_queues_vpdn.txt. Stops at the first failed step; every wait is bounded. The posts (post_vpds.sh, post_vpdn.sh) are separate.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; CS=$PWD/$V/cmds_pds; CN=$PWD/$V/cmds_pdn; Q=$PWD/$TD/stageL/run_queue_main.sh; LQ=$PWD/$V/run_lr_queue.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261029a; PL=$B/pruned_best_checkpoints_20261029_pds.txt; NEWT=tests/test_plan_detach_with_selective_distill.py
t0=$(date +%s)
until grep -q '^rc=' $RUNS/pds_suite21.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT suite21"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/pds_suite21.status || { echo "suite21 failed"; tail -5 $RUNS/pds_suite21.log; exit 1; }
[ ! -s $S/suite21_new_failures.txt ] || { echo "suite21 new failures"; cat $S/suite21_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend19.txt ] || { awk '{print $2}' $V/SOURCE_DIGESTS_amend18.txt; echo $NEWT; } | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend19.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend19.txt || { echo "source changed since the amendment-19 pin"; exit 1; }
cmp -s <(awk '{print $2}' $V/SOURCE_DIGESTS_amend19.txt | sort) <( { awk '{print $2}' $V/SOURCE_DIGESTS_amend18.txt; echo $NEWT; } | sort -u) \
  || { echo "amend19 file list is not amend18 + the new test"; exit 1; }
cmp -s <(grep -v " $NEWT\$" $V/SOURCE_DIGESTS_amend19.txt | sort -k2) <(sort -k2 $V/SOURCE_DIGESTS_amend18.txt) || { echo "an amend18 file changed"; exit 1; }
echo "pin amend19: $(wc -l < $V/SOURCE_DIGESTS_amend19.txt) files (amend18 bytes unchanged + $NEWT)"
[ -s $SNAP.sha256 ] || { echo "snapshot $SNAP missing"; exit 1; }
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
waitg 4
mkdir -p $B/cmds_pds $B/cmds_pdn; cp $CS/*.cmd $B/cmds_pds/; cp $CN/*.cmd $B/cmds_pdn/
bash $Q ${G[0]} $B 1800 $CS/td1_coco_V6c1fK64apG0PS_gatePDS1_s42.cmd > $V/gate_vpds_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $CS/td1_coco_V6c1fK64apG0PSPDTS_smoke5_s42.cmd > $V/gate_vpds_g2.log 2>&1 & p2=$!
bash $Q ${G[2]} $B 1800 $CN/td1_nus_V6fK64apG0PS_gatePDN1_s42.cmd > $V/gate_vpdn_g1.log 2>&1 & p3=$!
bash $Q ${G[3]} $B 3600 $CN/td1_nus_V6fK64apG0PSPDT_smoke5_s42.cmd > $V/gate_vpdn_g2.log 2>&1 & p4=$!
gf=0; for p in $p1 $p2 $p3 $p4; do wait $p || gf=1; done; [ $gf -eq 0 ] || { echo "a gate cell failed"; exit 1; }
for L in $B/td1_coco_V6c1fK64apG0PSPDTS_smoke5_s42.log $B/td1_nus_V6fK64apG0PSPDT_smoke5_s42.log; do
  grep -q "skipped due to error" $L && { echo "smoke: a mid-eval was skipped due to an error ($L)"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "smoke: no epoch-4 checkpoint line ($L)"; exit 1; }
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
inv = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "free_router": "anchors",
       "routing_key_source": "packed_residual", "patch_value_source": "residual", "routing_space": "adapted", "routing_plan_detach_pool": "True",
       "cibhash_slot_negatives": "none", "cibhash_dynamic_tau_space": "raw", "slot_sequential_residual": "False", "route_global_text": "False"}
GATES = [("coco", "V6c1fK64apG0PS_gatePDS1", "V6c1fK64apG0PS_N44", "V6c1fK64apG0PSPDTS_smoke5",
          {**inv, "lambda_wasserstein": "0.05", "plan_distill_select": "kl_lowest", "plan_distill_keep": "0.5"}),
         ("nus", "V6fK64apG0PS_gatePDN1", "V6fK64apG0PS_N9", "V6fK64apG0PSPDT_smoke5",
          {**inv, "lambda_wasserstein": "0.15", "plan_distill_select": "all", "plan_distill_keep": "1.0"})]
ok = True
for ds, g, b, sm, want in GATES:
    g1, base = rows(runs[(ds, g, "42")]), rows(runs[(ds, b, "42")])
    tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
    print(f"G1 {ds}: unchanged base command reproduces {b} s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
    d = runs[(ds, sm, "42")]; a = args(d); r = rows(d)
    bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
    nonfin = [(e, k) for e, x in r.items() for k, v in x.items() if k.startswith("train_") and v not in ("", None) and not math.isfinite(float(v))]
    c0, b0 = float(r[0]["train_loss"]), float(base[0]["train_loss"])
    acted = abs(c0 - b0) > 1e-5
    ev = r.get(4, {}).get("eval_mAP_at_R", "")
    kf = [r[e].get("train_plan_distill_kept_frac") for e in sorted(r)]
    kf_ok = all(x not in ("", None) and 0.0 < float(x) < 1.0 for x in kf) if want["plan_distill_select"] == "kl_lowest" else all(x in (None, "") for x in kf)
    good = not bad and not nonfin and acted and ev not in ("", None) and max(r) >= 4 and kf_ok
    print(f"G2 {ds} {sm}: args mismatches {bad}; epochs {sorted(r)}; non-finite {nonfin[:3]}; epoch-0 train_loss {c0:.5f} vs base {b0:.5f} "
          f"(different required: {acted}); kept_frac {kf[:2]}... ok {kf_ok}; eval e004 mAP@R {ev} -> {good}")
    ok = ok and not diff and good
sys.exit(0 if ok else 1)
PYEOF
echo "gates passed $(date '+%F %T')"
# (disk) the four gate / smoke runs are read only by the checks above: record and delete their weights (logs, args, log.csv kept)
GW=$B/deleted_gate_smoke_weights_20261029_pds.txt; echo "# $(date '+%F %T') gate/smoke weights of addenda PDS/PDN after the gate checks passed: path sha256[:16] bytes" >> $GW
for t in td1_coco_V6c1fK64apG0PS_gatePDS1_s42 td1_coco_V6c1fK64apG0PSPDTS_smoke5_s42 td1_nus_V6fK64apG0PS_gatePDN1_s42 td1_nus_V6fK64apG0PSPDT_smoke5_s42; do
  for f in /home/yschoi/GroundedDNA/result/*_${t}+bs*/model_state_dict.pth /home/yschoi/GroundedDNA/result/*_${t}+bs*/model_state_dict_best.pth; do
    [ -f "$f" ] || continue; echo "$f $(sha256sum "$f" | cut -c1-16) $(stat -c %s "$f")" >> $GW; rm -f "$f"; done
done
guard 22
waitg 6
for i in 0 1 2; do s=$((42 + i)); f=$CS/td1_coco_V6c1fK64apG0PSPDTS_N44_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vpds_q$i env PRUNE_LOG=$PL bash $LQ ${G[$i]} 10800 $f | head -1; done
echo 3 > $V/n_queues_vpds.txt
for i in 0 1 2; do s=$((42 + i)); f=$CN/td1_nus_V6fK64apG0PSPDT_N9_s$s.cmd; [ -s $f ] || { echo "missing $f"; exit 1; }
  $T vpdn_q$i env PRUNE_LOG=$PL bash $LQ ${G[$((3 + i))]} 7200 $f | head -1; done
echo 3 > $V/n_queues_vpdn.txt
echo "launched 3 PDS + 3 PDN cells $(date '+%F %T')"
