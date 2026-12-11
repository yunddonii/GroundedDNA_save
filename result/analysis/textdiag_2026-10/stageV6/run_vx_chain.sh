#!/usr/bin/env bash
# Addendum X chain (2026-10-22): gates (COCO OFF smoke on v6c1f = OFF N44 s42 epochs 0-1; C1 5-epoch ON smoke) -> 9 cells as 9 queues (tmux vx_q0..vx_q8,
# GPUs 0-5, three GPUs carry two) -> n_queues_vx.txt -> post_c1f.sh coco. Stops at the first failed step; bounded waits.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_c1f; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend11.txt || { echo "trainer source changed since the amendment-11 pin"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_c1f; cp $C/*.cmd $B/cmds_c1f/
bash $Q ${G[0]} $B 1800 $C/td1_coco_V6c1fK64G0OFF_smoke_s42.cmd > $V/gate_vx_off.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_coco_V6c1fK64apG0PS_smoke5_s42.cmd > $V/gate_vx_on.log 2>&1 & p2=$!
wait $p1 || { echo "OFF smoke failed"; exit 1; }; wait $p2 || { echo "ON smoke failed"; exit 1; }
L=$B/td1_coco_V6c1fK64apG0PS_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, sys
B = sys.argv[1]
new = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
old = {tuple(l.split()[:3]): l.split()[3] for l in open("/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
a, b = rows(new[("coco", "V6c1fK64G0OFF_smoke", "42")]), rows(old[("coco", "S2cK64G0OFF_N44", "42")])
tr = [k for k in b[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if a[e][k] != b[e][k]]
print(f"G1 COCO OFF smoke on v6c1f = S2cK64G0OFF_N44 s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
d2 = new[("coco", "V6c1fK64apG0PS_smoke5", "42")]; sm = rows(d2); at = open(d2 + "/args.txt").read(); lines = at.splitlines()
flag = [l for l in lines if l.startswith("text_whiten_per_slot-")]; ac = [l for l in lines if l.startswith("axis_center-")]
ok2 = 4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and flag and flag[0].endswith("True") and ac and ac[0].endswith("none") and "mscoco_clip_tokens_s1_v6c1f" in at
print(f"G2 C1 ON smoke: eval_mAP_at_R e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {flag}; {ac} -> {bool(ok2)}")
sys.exit(0 if (not diff and ok2) else 1)
PYEOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
CELLS=(td1_coco_V6c1fK64apG0PS_N44_s42 td1_coco_V6c1fK64apG0PS_N44_s43 td1_coco_V6c1fK64apG0PS_N44_s44
       td1_coco_V6c1fK64apG0PSP_N44_s42 td1_coco_V6c1fK64apG0PSP_N44_s43 td1_coco_V6c1fK64apG0PSP_N44_s44
       td1_coco_V6c1fK64apG0PS_N39_s42 td1_coco_V6c1fK64apG0PS_N39_s43 td1_coco_V6c1fK64apG0PS_N39_s44)
for i in 0 1 2 3 4 5 6 7 8; do [ -s $C/${CELLS[$i]}.cmd ] || { echo "missing ${CELLS[$i]}"; exit 1; }
  g=${G[$(( i % 6 ))]}; $T vx_q$i bash $Q $g $B 14400 $C/${CELLS[$i]}.cmd | head -1; sleep 20; done
echo 9 > $V/n_queues_vx.txt
$T vx_post bash $PWD/$V/post_c1f.sh coco | head -1
echo "launched 9 COCO C1 cells and the post $(date '+%F %T')"
