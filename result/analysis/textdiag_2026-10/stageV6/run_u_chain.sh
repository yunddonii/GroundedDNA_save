#!/usr/bin/env bash
# Addendum U chain (2026-10-22): suite11 must pass -> pin amend11 (the amend10 file list) -> gates G1 (unchanged v6 base command reproduces
# td1_nus_V6K64apG0_N9_s42 epochs 0-1) and G2 (arm 5-epoch smoke) -> 12 arm cells as 6 queues (tmux u_q0..u_q5) -> n_queues_u.txt.
# Stops at the first failed step.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; V=$TD/stageV6; C=$PWD/$V/cmds_u; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
until grep -q '^rc=' $RUNS/v6u_suite11.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "TIMEOUT suite11"; exit 1; }; sleep 30; done
grep -q '^rc=0' $RUNS/v6u_suite11.status || { echo "suite11 failed"; tail -5 $RUNS/v6u_suite11.log; exit 1; }
[ ! -s $S/suite11_new_failures.txt ] || { echo "suite11 new failures"; cat $S/suite11_new_failures.txt; exit 1; }
[ -s $V/SOURCE_DIGESTS_amend11.txt ] || awk '{print $2}' $S/SOURCE_DIGESTS_amend10.txt | sort -u | xargs sha256sum > $V/SOURCE_DIGESTS_amend11.txt
sha256sum -c --quiet $V/SOURCE_DIGESTS_amend11.txt || { echo "source changed since the amendment-11 pin"; exit 1; }
echo "pin amend11: $(wc -l < $V/SOURCE_DIGESTS_amend11.txt) files"
freeg() { local g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || echo $g; done; }
t1=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 2 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
mkdir -p $B/cmds_u; cp $C/*.cmd $B/cmds_u/
if grep -q " V6K64apG0_gateU1 42 " $B/eval_runs.txt && grep -q " V6K64apG0PS_smoke5 42 " $B/eval_runs.txt; then
  echo "gate cells already ran (rc 0 in eval_runs.txt); re-checking their outputs only"
else
bash $Q ${G[0]} $B 1800 $C/td1_nus_V6K64apG0_gateU1_s42.cmd > $V/gate_u_g1.log 2>&1 & p1=$!
bash $Q ${G[1]} $B 3600 $C/td1_nus_V6K64apG0PS_smoke5_s42.cmd > $V/gate_u_g2.log 2>&1 & p2=$!
wait $p1 || { echo "G1 cell failed"; exit 1; }; wait $p2 || { echo "G2 cell failed"; exit 1; }
fi
L=$B/td1_nus_V6K64apG0PS_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "G2: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "G2: no epoch-4 checkpoint line"; exit 1; }
env -u PYTHONPATH $PY - "$B" <<'EOF' || exit 1
import csv, sys
B = sys.argv[1]
# (2026-10-22 fix) key by (dataset, arm, seed): keyed by arm alone the last of the three N9 seeds (s44) was compared with the s42 gate
runs = {tuple(l.split()[:3]): l.split()[3] for l in open(B + "/eval_runs.txt") if len(l.split()) == 4}
def rows(arm, seed="42"): return {int(r["epoch"]): r for r in csv.DictReader(open(runs[("nus", arm, seed)] + "/log.csv"))}
g1, base = rows("V6K64apG0_gateU1"), rows("V6K64apG0_N9")
tr = [k for k in base[0] if k.startswith("train_")]
diff = [(e, k) for e in (0, 1) for k in tr if g1[e][k] != base[e][k]]
print(f"G1 unchanged base command reproduces td1_nus_V6K64apG0_N9_s42 on {len(tr)} train columns x 2 epochs: {not diff} {diff[:3]}")
sm = rows("V6K64apG0PS_smoke5"); at = open(runs[("nus", "V6K64apG0PS_smoke5", "42")] + "/args.txt").read().splitlines()
flag = [l for l in at if l.startswith("text_whiten_per_slot-")]; ac = [l for l in at if l.startswith("axis_center-")]
ok2 = 4 in sm and sm[4].get("eval_mAP_at_R", "") != "" and flag and flag[0].endswith("True") and ac and ac[0].endswith("none")
print(f"G2 arm smoke: eval_mAP_at_R e004 {sm.get(4, {}).get('eval_mAP_at_R')}; {flag}; {ac} -> {bool(ok2)}")
sys.exit(0 if (not diff and ok2) else 1)
EOF
t2=$(date +%s); mapfile -t G < <(freeg)
until [ ${#G[@]} -ge 6 ]; do [ $(( $(date +%s) - t2 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; mapfile -t G < <(freeg); done
QS=("td1_nus_V6K64apG0PS_N14_s42 td1_flickr_V6K64apG0PS_N4_s42" "td1_nus_V6K64apG0PS_N14_s43 td1_flickr_V6K64apG0PS_N4_s43"
    "td1_nus_V6K64apG0PS_N14_s44 td1_flickr_V6K64apG0PS_N4_s44" "td1_nus_V6K64apG0PS_N9_s42 td1_flickr_V6K64apG0PS_N9_s42"
    "td1_nus_V6K64apG0PS_N9_s43 td1_flickr_V6K64apG0PS_N9_s43" "td1_nus_V6K64apG0PS_N9_s44 td1_flickr_V6K64apG0PS_N9_s44")
for i in 0 1 2 3 4 5; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T u_q$i bash $Q ${G[$i]} $B 7200 "${args[@]}" | head -1
done
echo 6 > $V/n_queues_u.txt
echo "launched 12 arm cells in 6 queues $(date '+%F %T')"
