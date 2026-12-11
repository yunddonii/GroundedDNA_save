#!/usr/bin/env bash
# Terminal refit resource monitor (2026-11-05; decision_vg_completed_refit_only_20261105). Metadata only, every 60 s. Watches only this job's python processes.
# ALERT at /home free <= 4150 MiB, /data free <= 30 GiB, or own route footprint >= 14000 MiB. PAUSE (SIGSTOP, reversible, nothing deleted, no resume by itself) at /home free <= 4100 MiB, /data free <= 22 GiB, footprint >= 16000 MiB, or 3 h.
# Exits when runs/terminal_refit.status has content.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT/route_r2/refit_out; mkdir -p $K; L=$K/monitor.log; A=$K/MONITOR_ALERT; P=$K/MONITOR_PAUSED
ROUTE=/data/yschoi/gdna_terminal_route; RUNS=/data/yschoi/gdna_p3exec_authority/runs; ST=$RUNS/terminal_refit.status; t0=$(date +%s); PAT="python.*entry_route\.py.*(V6c1fK64apG0PSLT10W15RF|S2cK64G0OFFW15RF)"
stop_own() { local pids; pids=$(pgrep -f "$PAT" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$pids"; }
while :; do
  now=$(date '+%F %T'); hk=$(df -k --output=avail /home | tail -1); dk=$(df -k --output=avail /data | tail -1); ob=$(du -sb $ROUTE 2>/dev/null | cut -f1); ob=${ob:-0}; hm=$((hk / 1024)); dm=$((dk / 1024)); om=$((ob / 1048576)); np=$(pgrep -f "$PAT" | wc -l); ses=$(tmux ls 2>/dev/null | grep -c '^rtc_')
  echo "$now home_free_MiB=$hm data_free_MiB=$dm own_MiB=$om own_procs=$np rtc_sessions=$ses" >> $L
  if [ "$hm" -le 4100 ] || [ "$dm" -le $((22 * 1024)) ] || [ "$om" -ge 16000 ]; then
    if [ ! -e $P ]; then echo "$now PAUSED pids=[$(stop_own)] home=$hm data=$dm own=$om" | tee -a $L > $P; fi
  elif [ "$hm" -le 4150 ] || [ "$dm" -le $((30 * 1024)) ] || [ "$om" -ge 14000 ]; then
    [ -e $A ] || echo "$now ALERT home=$hm data=$dm own=$om" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now terminal_refit finished; monitor exits" >> $L; exit 0; }
  if [ $(( $(date +%s) - t0 )) -gt 10800 ]; then echo "$now MONITOR 3 h LIMIT, PAUSED pids=[$(stop_own)]" | tee -a $L > $P; exit 0; fi
  sleep 60
done
