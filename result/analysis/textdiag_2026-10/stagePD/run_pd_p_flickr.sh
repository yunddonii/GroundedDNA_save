# Addendum Q, Flickr25K: one real cell first (eval columns, e004, no skipped mid-eval), then the other 14 cells in 6 queues.
set -u
cd /home/yschoi/gdna_textdiag || exit 90
TD=result/analysis/textdiag_2026-10; S=$TD/stagePD; C=$PWD/$S/cmds_p_flickr
T=/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh; Q=$TD/stageL/run_queue_main.sh
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
sha256sum -c --quiet $S/SOURCE_DIGESTS_amend8.txt || { echo "source changed since the amendment-8 pin"; exit 1; }
for g in 0 1 2 3 4 5; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g); k=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
  [ "$k" -eq 0 ] || { echo "GPU $g busy ($k processes)"; exit 1; }; done
mkdir -p $B/cmds_p_flickr; cp $C/*.cmd $B/cmds_p_flickr/
first=td1_flickr_S2condK64apG0_N4_s42
bash $Q 0 $B 3600 $C/$first.cmd > $S/first_cell_p_flickr.log 2>&1 || { echo "first cell failed"; exit 1; }
grep -q "skipped due to error" $B/$first.log && { echo "first cell: a mid-eval was skipped due to an error"; exit 1; }
grep -q "\[epoch-ckpt\] epoch 4" $B/$first.log || { echo "first cell: no epoch-checkpoint line"; exit 1; }
$PY - <<'PYEOF' || exit 1
import csv, glob, sys
d = glob.glob("/home/yschoi/GroundedDNA/result/*_td1_flickr_S2condK64apG0_N4_s42+*"); assert len(d) == 1, d
rows = list(csv.DictReader(open(d[0] + "/log.csv"))); args = open(d[0] + "/args.txt").read()
ok = len(rows) == 5 and rows[-1].get("eval_mAP_at_R", "") != "" and "flickr25k_clip_tokens_s1_s2cond" in args
print("first cell rows", len(rows), "eval mAP@R", rows[-1].get("eval_mAP_at_R"), "s2cond in args", "flickr25k_clip_tokens_s1_s2cond" in args)
sys.exit(0 if ok else 1)
PYEOF
q=( "S2condK64apG0P_N4_s42 S2condK64G0OFF_N4_s42" "S2condK64apG0_N4_s43 S2condK64apG0P_N4_s43 S2condK64G0OFF_N4_s43"
    "S2condK64apG0_N4_s44 S2condK64apG0P_N4_s44 S2condK64G0OFF_N4_s44" "S2condK64apG0_N9_s42 S2condK64G0OFF_N9_s42"
    "S2condK64apG0_N9_s43 S2condK64G0OFF_N9_s43" "S2condK64apG0_N9_s44 S2condK64G0OFF_N9_s44" )
n=1; for i in 0 1 2 3 4 5; do files=(); for t in ${q[$i]}; do [ -s $C/td1_flickr_$t.cmd ] || { echo "missing $t"; exit 1; }; files+=($C/td1_flickr_$t.cmd); n=$((n+1)); done
  $T pdp_flickr25k_q$i bash $PWD/$Q $i $B 7200 "${files[@]}" | head -1; done
[ $n -eq 15 ] || { echo "expected 15 cells, got $n"; exit 1; }
echo 6 > $S/n_queues_p_flickr25k.txt; echo "run_pd_p_flickr rc=0 $(date '+%F %T')"; exit 0
