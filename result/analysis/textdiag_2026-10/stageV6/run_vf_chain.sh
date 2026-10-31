#!/usr/bin/env bash
# Addendum W chain (2026-10-22): gates G1 (OFF smokes on both v6f caches = matched OFF epochs 0-1) and G2 (NUS 5-epoch ON smoke), then 18 cells
# as 6 queues of 3 (tmux vf_q0..vf_q5), then n_queues_vf.txt, then the two post chains. Stops at the first failed step; waits bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds_v6f; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend11.txt || { echo "trainer source changed since the amendment-11 pin"; exit 1; }
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 3 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_v6f; cp $C/*.cmd $B/cmds_v6f/
bash $Q ${G[0]} $B 1800 $C/td1_nus_V6fK64G0OFF_smoke_s42.cmd > $V/gate_vf_off_nus.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 1800 $C/td1_flickr_V6fK64G0OFF_smoke_s42.cmd > $V/gate_vf_off_flickr.log 2>&1 & p2=$!
bash $Q ${G[2]} $B 3600 $C/td1_nus_V6fK64apG0PS_smoke5_s42.cmd > $V/gate_vf_on.log 2>&1 & p3=$!
wait $p1 || { echo "OFF smoke NUS failed"; exit 1; }; wait $p2 || { echo "OFF smoke Flickr failed"; exit 1; }; wait $p3 || { echo "ON smoke failed"; exit 1; }
L=$B/td1_nus_V6fK64apG0PS_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, sys
B = sys.argv[1]
new = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
old = {tuple(l.split()[:3]): l.split()[3] for l in open("/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
ok = True
for ds, ref in (("nus", "S2cK64G0OFF_N9"), ("flickr25k", "S2condK64G0OFF_N9")):
    a, b = rows(new[(ds, "V6fK64G0OFF_smoke", "42")]), rows(old[(ds, ref, "42")])
    tr = [k for k in b[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if a[e][k] != b[e][k]]
    print(f"G1 {ds} OFF smoke on v6f = {ref} s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}"); ok = ok and not diff
d2 = new[("nus", "V6fK64apG0PS_smoke5", "42")]; sm = rows(d2); at = open(d2 + "/args.txt").read()
lines = at.splitlines(); flag = [l for l in lines if l.startswith("text_whiten_per_slot-")]; ac = [l for l in lines if l.startswith("axis_center-")]
ok2 = 4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and flag and flag[0].endswith("True") and ac and ac[0].endswith("none") and "nuswide_clip_tokens_s1_v6f" in at
print(f"G2 NUS ON smoke: eval_mAP_at_R e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {flag}; {ac} -> {bool(ok2)}")
sys.exit(0 if (ok and ok2) else 1)
PYEOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
QS=("td1_nus_V6fK64apG0PS_N14_s42 td1_flickr_V6fK64apG0PS_N4_s42 td1_flickr_V6fK64apG0PSP_N4_s42"
    "td1_nus_V6fK64apG0PS_N14_s43 td1_flickr_V6fK64apG0PS_N4_s43 td1_flickr_V6fK64apG0PSP_N4_s43"
    "td1_nus_V6fK64apG0PS_N14_s44 td1_flickr_V6fK64apG0PS_N4_s44 td1_flickr_V6fK64apG0PSP_N4_s44"
    "td1_nus_V6fK64apG0PS_N9_s42 td1_nus_V6fK64apG0PSP_N9_s42 td1_flickr_V6fK64apG0PS_N9_s42"
    "td1_nus_V6fK64apG0PS_N9_s43 td1_nus_V6fK64apG0PSP_N9_s43 td1_flickr_V6fK64apG0PS_N9_s43"
    "td1_nus_V6fK64apG0PS_N9_s44 td1_nus_V6fK64apG0PSP_N9_s44 td1_flickr_V6fK64apG0PS_N9_s44")
for i in 0 1 2 3 4 5; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T vf_q$i bash $Q ${G[$i]} $B 7200 "${args[@]}" | head -1
done
echo 6 > $V/n_queues_vf.txt
$T vf_post_nus bash $PWD/$V/post_vf.sh nus | head -1; $T vf_post_flickr bash $PWD/$V/post_vf.sh flickr25k | head -1
echo "launched 18 cells in 6 queues and the two posts $(date '+%F %T')"
