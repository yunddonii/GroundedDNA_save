#!/usr/bin/env bash
# Addendum Z-C chain (2026-10-23, D3 confirmation on MS-COCO): pin amend13 must hold (suite13 passed with this source) -> gates G1c (unchanged X
# command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 epochs 0-1) and G2c (arm COCO 5-epoch smoke: flags in args, eval at e004, checkpoint,
# kept fraction in [.49, .52]) -> 6 cells as 6 queues of 1 (tmux vzc_q0..vzc_q5) -> n_queues_vzc.txt -> post_vzc.sh coco (tmux vzc_post).
# Stops at the first failed step; every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_zc; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend13.txt || { echo "source changed since the amendment-13 pin"; exit 1; }
echo "pin amend13: $(wc -l < $V/SOURCE_DIGESTS_amend13.txt) files hold"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_zc; cp $C/*.cmd $B/cmds_zc/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64apG0PS_gateZC1_s42.cmd > $V/gate_vzc_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PSS_smoke5_s42.cmd > $V/gate_vzc_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1c cell failed"; exit 1; }; wait $p2 || { echo "G2c cell failed"; exit 1; }
L=$B/td1_coco_V6c1fK64apG0PSS_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2c: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2c: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
g1, base = rows(runs[("coco", "V6c1fK64apG0PS_gateZC1", "42")]), rows(runs[("coco", "V6c1fK64apG0PS_N44", "42")])
tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1c unchanged X command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
d2 = runs[("coco", "V6c1fK64apG0PSS_smoke5", "42")]; sm = rows(d2); lines = open(d2 + "/args.txt").read().splitlines()
sel = [l for l in lines if l.startswith("plan_distill_select-")]; kp = [l for l in lines if l.startswith("plan_distill_keep-")]
fr = [float(sm[e]["train_plan_distill_kept_frac"]) for e in range(5)]
ok2 = (4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and sel and sel[0].endswith("kl_lowest") and kp and kp[0].endswith("0.5")
       and all(0.49 <= x <= 0.52 for x in fr))
print(f"G2c arm smoke: eval e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {sel} {kp}; kept fraction by epoch {[round(x, 4) for x in fr]} -> {bool(ok2)}")
sys.exit(0 if (not diff and ok2) else 1)
PYEOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
QS=(td1_coco_V6c1fK64apG0PSS_N44_s42 td1_coco_V6c1fK64apG0PSS_N44_s43 td1_coco_V6c1fK64apG0PSS_N44_s44
    td1_coco_V6c1fK64apG0PSS_N39_s42 td1_coco_V6c1fK64apG0PSS_N39_s43 td1_coco_V6c1fK64apG0PSS_N39_s44)
for i in 0 1 2 3 4 5; do
  [ -s $C/${QS[$i]}.cmd ] || { echo "missing ${QS[$i]}"; exit 1; }
  $T vzc_q$i bash $Q ${G[$i]} $B 10800 $C/${QS[$i]}.cmd | head -1
done
echo 6 > $V/n_queues_vzc.txt
$T vzc_post bash $PWD/$V/post_vzc.sh coco | head -1
echo "launched 6 COCO D3 cells and the post $(date '+%F %T')"
