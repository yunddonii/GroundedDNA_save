#!/usr/bin/env bash
# Addendum H finisher (after the 2026-10-15 disk-full kill): wait for pdh_off_q0-2, re-run the job file once more on the same GPUs
# (the runner skips finished students, so only the killed ones run), then the H post. Bounded waits.
set -u
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD; RUNS=/data/yschoi/gdna_p3exec_authority/runs
B=/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013; t0=$(date +%s)
for q in 0 1 2; do until grep -q '^rc=' "$RUNS/pdh_off_q$q.status" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 14400 ] && { echo "TIMEOUT pdh_off_q$q"; exit 1; }; sleep 60; done; done
pids=(); for q in 0 1 2; do bash $S/run_offline_queue_h.sh $q $B 3600 $S/offline_jobs_h.txt 3 $q > $S/h_rerun_q$q.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "reruns rc=$rc; students recorded: $(sort -u $B/offline_runs_h.txt | wc -l)"
echo 3 > $S/n_queues_h.txt
bash $S/post_pd_h.sh; prc=$?
echo "run_h_finish rc=$(( rc | prc ))"; exit $(( rc | prc ))
