#!/usr/bin/env bash
# axes_v6 base cells (addendum T, 2026-10-22): wait for the ON 5-epoch smoke, check it (rc 0, no "skipped due to error", an epoch-4
# checkpoint line, eval_mAP_at_R written at epoch 4, v6 cache in args.txt), then wait for 6 idle GPUs and run the 18 cells as 6 queues
# (tmux v6_q0..v6_q5, stageL/run_queue_main.sh), and write n_queues_v6.txt for post_v6.sh. Stops at the first failed check.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; V=$TD/stageV6; C=$PWD/$V/cmds; Q=$PWD/$TD/stageL/run_queue_main.sh
RUNS=/data/yschoi/gdna_p3exec_authority/runs; T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
t0=$(date +%s)
until grep -q '^rc=' $RUNS/v6_smoke5_on.status 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 3600 ] && { echo "TIMEOUT smoke"; exit 1; }; sleep 20; done
grep -q '^rc=0' $RUNS/v6_smoke5_on.status || { echo "smoke rc != 0"; exit 1; }
L=$B/td1_nus_V6K64apG0_smoke5_s42.log
grep -q "skipped due to error" $L && { echo "smoke: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $L || { echo "smoke: no epoch-4 checkpoint line"; exit 1; }
d=$(awk '$2 == "V6K64apG0_smoke5" {print $4}' $B/eval_runs.txt | tail -1); [ -d "$d" ] || { echo "smoke run dir missing"; exit 1; }
$PY - "$d" <<'EOF' || exit 1
import csv, sys
d = sys.argv[1]; rows = {int(r["epoch"]): r for r in csv.DictReader(open(d + "/log.csv"))}
at = open(d + "/args.txt").read()
ok = 4 in rows and rows[4].get("eval_mAP_at_R", "") not in ("", None) and "nuswide_clip_tokens_s1_v6" in at and "captions_axes_v6r1" in at
print("smoke epoch-4 eval_mAP_at_R:", rows.get(4, {}).get("eval_mAP_at_R"), "| v6 cache + captions in args:", "nuswide_clip_tokens_s1_v6" in at and "captions_axes_v6r1" in at)
sys.exit(0 if ok else 1)
EOF
free() { local n=0 g u; for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u" || n=$((n + 1)); done; echo $n; }
t1=$(date +%s); until [ "$(free)" -ge 6 ]; do [ $(( $(date +%s) - t1 )) -gt 7200 ] && { echo "6 GPUs not free for 2 h"; exit 1; }; sleep 60; done
mkdir -p $B/cmds; cp $C/*.cmd $B/cmds/
QS=("td1_nus_V6K64apG0_N14_s42 td1_flickr_V6K64apG0_N4_s42 td1_flickr_V6K64apG0P_N4_s42"
    "td1_nus_V6K64apG0_N14_s43 td1_flickr_V6K64apG0_N4_s43 td1_flickr_V6K64apG0P_N4_s43"
    "td1_nus_V6K64apG0_N14_s44 td1_flickr_V6K64apG0_N4_s44 td1_flickr_V6K64apG0P_N4_s44"
    "td1_nus_V6K64apG0_N9_s42 td1_nus_V6K64apG0P_N9_s42 td1_flickr_V6K64apG0_N9_s42"
    "td1_nus_V6K64apG0_N9_s43 td1_nus_V6K64apG0P_N9_s43 td1_flickr_V6K64apG0_N9_s43"
    "td1_nus_V6K64apG0_N9_s44 td1_nus_V6K64apG0P_N9_s44 td1_flickr_V6K64apG0_N9_s44")
for i in 0 1 2 3 4 5; do
  args=(); for t in ${QS[$i]}; do [ -s $C/$t.cmd ] || { echo "missing $t"; exit 1; }; args+=($C/$t.cmd); done
  $T v6_q$i bash $Q $i $B 7200 "${args[@]}" | head -1
done
echo 6 > $V/n_queues_v6.txt
echo "launched 18 cells in 6 queues $(date '+%F %T')"
