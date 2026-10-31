#!/usr/bin/env bash
# Addendum Y chain (2026-10-22, D1 + D2): suite12 must pass (0 new failures, mutants 8 / 9 with D4 unreachable by design) -> pin amend12 ->
# gates G1 (unchanged W command reproduces td1_nus_V6fK64apG0PS_N9_s42 epochs 0-1) and G2 (arm 5-epoch smoke: flags in args, eval at e004,
# checkpoint, train_anchor_ss_p 0 at epoch 0 and rising, student-routed fraction > 0 by epoch 4) -> 12 cells as 6 queues of 2 (tmux vy_q0..vy_q5)
# -> n_queues_vy.txt -> the two posts. Stops at the first failed step; every wait is bounded.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; C=$PWD/$V/cmds_y; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
until grep -q '^rc=' $RUNS/vy_suite12.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "TIMEOUT suite12"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/vy_suite12.status || { echo "suite12 failed"; tail -5 $RUNS/vy_suite12.log; exit 1; }
[ ! -s $S/suite12_new_failures.txt ] || { echo "suite12 new failures"; cat $S/suite12_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend12.txt ] || awk '{print $2}' $V/SOURCE_DIGESTS_amend11.txt | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend12.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend12.txt || { echo "source changed since the amendment-12 pin"; exit 1; }
echo "pin amend12: $(wc -l < $V/SOURCE_DIGESTS_amend12.txt) files"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_y; cp $C/*.cmd $B/cmds_y/
bash $Q ${G[0]} $B 1800 $C/td1_nus_V6fK64apG0PS_gateY1_s42.cmd > $V/gate_vy_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_nus_V6fK64apG0PSD_smoke5_s42.cmd > $V/gate_vy_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2 cell failed"; exit 1; }
L=$B/td1_nus_V6fK64apG0PSD_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'PYEOF' || exit 1
import csv, sys
B = sys.argv[1]
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(d): return {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
g1, base = rows(runs[("nus", "V6fK64apG0PS_gateY1", "42")]), rows(runs[("nus", "V6fK64apG0PS_N9", "42")])
tr = [k for k in base[0] if k.startswith("train_")]; diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1 unchanged W command reproduces td1_nus_V6fK64apG0PS_N9_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
d2 = runs[("nus", "V6fK64apG0PSD_smoke5", "42")]; sm = rows(d2); lines = open(d2 + "/args.txt").read().splitlines()
src = [l for l in lines if l.startswith("anchor_ss_source-")]; pend = [l for l in lines if l.startswith("anchor_ss_p_end-")]
p = [float(sm[e]["train_anchor_ss_p"]) for e in range(5)]; fr = [float(sm[e]["train_student_routed_frac"]) for e in range(5)]
ok2 = (4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and src and src[0].endswith("free_router") and pend and pend[0].endswith("0.5")
       and p[0] == 0.0 and all(b > a for a, b in zip(p, p[1:])) and fr[0] == 0.0 and fr[4] > 0.0)
print(f"G2 arm smoke: eval e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {src}; p by epoch {[round(x, 3) for x in p]}; student-routed fraction {[round(x, 3) for x in fr]} -> {bool(ok2)}")
sys.exit(0 if (not diff and ok2) else 1)
PYEOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
QS=("td1_nus_V6fK64apG0PSD_N14_s42 td1_flickr_V6fK64apG0PSD_N4_s42" "td1_nus_V6fK64apG0PSD_N14_s43 td1_flickr_V6fK64apG0PSD_N4_s43"
    "td1_nus_V6fK64apG0PSD_N14_s44 td1_flickr_V6fK64apG0PSD_N4_s44" "td1_nus_V6fK64apG0PSD_N9_s42 td1_flickr_V6fK64apG0PSD_N9_s42"
    "td1_nus_V6fK64apG0PSD_N9_s43 td1_flickr_V6fK64apG0PSD_N9_s43" "td1_nus_V6fK64apG0PSD_N9_s44 td1_flickr_V6fK64apG0PSD_N9_s44")
for i in 0 1 2 3 4 5; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T vy_q$i bash $Q ${G[$i]} $B 7200 "${args[@]}" | head -1
done
echo 6 > $V/n_queues_vy.txt
$T vy_post_nus bash $PWD/$V/post_vy.sh nus | head -1; $T vy_post_flickr bash $PWD/$V/post_vy.sh flickr25k | head -1
echo "launched 12 D1 + D2 cells and the two posts $(date '+%F %T')"
