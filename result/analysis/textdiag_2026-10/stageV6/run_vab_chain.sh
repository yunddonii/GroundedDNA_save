#!/usr/bin/env bash
# Addenda AA / AB chain (2026-10-25, grounded routing on MS-COCO N44): suite14 must pass (0 new failures, mutants 13 / 13) -> pin amend14 -> frozen
# source snapshot ra_20261025 for the router tools -> gates G1 (unchanged X command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 epochs 0-1), G2a (AA
# 5-epoch smoke) and G2b (AB 5-epoch smoke) -> 6 cells (AA and AB, seeds 42-44) as 6 queues of 1 (tmux vab_q0..vab_q5) -> n_queues_vab.txt ->
# post_vab.sh coco (tmux vab_post). Stops at the first failed step; every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; C=$PWD/$V/cmds_ab; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SNAP=/home/yschoi/gdna_textdiag_snap/ra_20261025
t0=$(date +%s)
until grep -q '^rc=' $RUNS/vab_suite14.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "TIMEOUT suite14"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/vab_suite14.status || { echo "suite14 failed"; tail -5 $RUNS/vab_suite14.log; exit 1; }
[ ! -s $S/suite14_new_failures.txt ] || { echo "suite14 new failures"; cat $S/suite14_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend14.txt ] || { awk '{print $2}' $V/SOURCE_DIGESTS_amend13.txt; echo tests/test_routing_space.py; } | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend14.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend14.txt || { echo "source changed since the amendment-14 pin"; exit 1; }
echo "pin amend14: $(wc -l < $V/SOURCE_DIGESTS_amend14.txt) files"
if [ ! -s $SNAP.sha256 ]; then
  mkdir -p $SNAP && rsync -a --prune-empty-dirs --include='*/' --include='*.py' --exclude='*' --exclude='result/' --exclude='cache_eval/' --exclude='dataset/' \
    --exclude='tests/' --exclude='logs/' --exclude='artifacts/' --exclude='baseline/' --exclude='docs/' --exclude='result_diagnostic/' --exclude='__pycache__/' ./ $SNAP/
  ( cd $SNAP && find . -name '*.py' -type f | sort | xargs sha256sum ) > $SNAP.sha256
fi
for f in model_siglip2.py loss_siglip2.py config.py train_siglip2.py dataloaders.py models/semantic_router.py; do cmp -s $f $SNAP/$f || { echo "snapshot differs from the pinned tree: $f"; exit 1; }; done
echo "snapshot $SNAP: $(wc -l < $SNAP.sha256) files, matches the pinned tree"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_ab; cp $C/*.cmd $B/cmds_ab/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64apG0PS_gateAB1_s42.cmd > $V/gate_vab_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PSA_smoke5_s42.cmd > $V/gate_vab_g2a.log 2>&1 & p2=$!
bash $Q ${G[2]} $B 3600 $C/td1_coco_V6c1fK64apG0PSG_smoke5_s42.cmd > $V/gate_vab_g2b.log 2>&1 & p3=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2a cell failed"; exit 1; }; wait $p3 || { echo "G2b cell failed"; exit 1; }
for arm in V6c1fK64apG0PSA V6c1fK64apG0PSG; do
  L=$B/td1_coco_${arm}_smoke5_s42.log
  grep -q "skipped due to error" $L && { echo "G2 $arm: a mid-eval was skipped due to an error"; exit 1; }
  grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2 $arm: no epoch-4 checkpoint line"; exit 1; }
done
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
def arg(d, k): return [l for l in open(d + "/args.txt").read().splitlines() if l.startswith(k + "-")]
g1, base = rows(runs[("coco", "V6c1fK64apG0PS_gateAB1", "42")]), rows(runs[("coco", "V6c1fK64apG0PS_N44", "42")])
tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1 unchanged X command reproduces td1_coco_V6c1fK64apG0PS_N44_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
da = runs[("coco", "V6c1fK64apG0PSA_smoke5", "42")]; sa = rows(da); rs = arg(da, "routing_space")
oka = 4 in sa and sa[4].get("eval_mAP_at_R", "") != "" and rs and rs[0].endswith("clip_dense")
print(f"G2a AA smoke: eval e004 {sa.get(4, {}).get('eval_mAP_at_R')}; {rs} -> {bool(oka)}")
db = runs[("coco", "V6c1fK64apG0PSG_smoke5", "42")]; sb = rows(db); lg = arg(db, "lambda_ground_distill")
gl = [float(sb[e]["train_loss_ground_distill"]) for e in range(5)]
okb = 4 in sb and sb[4].get("eval_mAP_at_R", "") != "" and lg and lg[0].endswith("0.5") and gl[4] > 0
print(f"G2b AB smoke: eval e004 {sb.get(4, {}).get('eval_mAP_at_R')}; {lg}; ground loss by epoch {[round(x, 4) for x in gl]} -> {bool(okb)}")
sys.exit(0 if (not diff and oka and okb) else 1)
PYEOF
fk=$(df -k --output=avail /home | tail -1); [ "$fk" -ge $((12 * 1024 * 1024)) ] || { echo "disk guard: $((fk / 1024 / 1024)) GB free < 12 GB (6 COCO cells need ~11 GB); not launching"; exit 1; }
echo "disk before cells: $((fk / 1024 / 1024)) GB free"
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
QS=(td1_coco_V6c1fK64apG0PSA_N44_s42 td1_coco_V6c1fK64apG0PSG_N44_s42 td1_coco_V6c1fK64apG0PSA_N44_s43
    td1_coco_V6c1fK64apG0PSG_N44_s43 td1_coco_V6c1fK64apG0PSA_N44_s44 td1_coco_V6c1fK64apG0PSG_N44_s44)
for i in 0 1 2 3 4 5; do
  [ -s $C/${QS[$i]}.cmd ] || { echo "missing ${QS[$i]}"; exit 1; }
  $T vab_q$i bash $Q ${G[$i]} $B 10800 $C/${QS[$i]}.cmd | head -1
done
echo 6 > $V/n_queues_vab.txt
$T vab_post bash $PWD/$V/post_vab.sh coco | head -1
echo "launched 6 COCO grounded-routing cells (AA x 3, AB x 3) and the post $(date '+%F %T')"
