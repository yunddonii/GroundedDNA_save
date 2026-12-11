#!/usr/bin/env bash
# FIXED-SGP LR05 resume monitor (amendment r3; decision_sgp_missing_order_20261105). monitor_lr05.sh with: unique status lr05r3_cells, unique output names, and the pause limited to python processes carrying this run's
# environment marker LR05R3_RUN=1 (not a tag match). Same limits: ALERT free <= 4500 MiB or footprint >= 1800 MiB; PAUSE (SIGSTOP, reversible, nothing deleted) free <= 4100 MiB or footprint >= 2000 MiB. Footprint = the /data route (incl. the retained smoke) + fixed_sgp_lr05. Exits on the status or after 3 h.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6/fixed_sgp_lr05; L=$K/out/monitor_r3.log; A=$K/out/MONITOR_ALERT_r3; P=$K/out/MONITOR_PAUSED_r3
ST=/data/yschoi/gdna_p3exec_authority/runs/lr05r3_cells.status; t0=$(date +%s)
own() { du -sbc /data/yschoi/gdna_fixedh_route $K 2>/dev/null | tail -1 | cut -f1; }
mine() { local p; for p in $(pgrep -f python); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx 'LR05R3_RUN=1' && echo $p; done; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((2000 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(mine | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((1800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now lr05r3_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "$now monitor timeout" >> $L; exit 0; }
  sleep 60
done
