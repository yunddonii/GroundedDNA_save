#!/usr/bin/env bash
# PCT resource monitor (copy of the PCS monitor; own alert 1800 / pause 2000 MiB on the /data route; /home thresholds unchanged). Metadata only, every 60 s: /home free MiB and this pilot's OWN footprint (the /data pct route + stagePCT).
# ALERT at free <= 4500 MiB or footprint >= 1800 MiB. PAUSE (SIGSTOP, reversible with SIGCONT, nothing deleted) of this pilot's own python processes (command line containing
# PCT0 tags or stagePCT/out/) at free <= 4100 MiB or footprint >= 2000 MiB. Exits when runs/pct_cells.status exists (unique to this pilot) or after 3 h.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCT; L=$K/out/monitor.log; A=$K/out/MONITOR_ALERT; P=$K/out/MONITOR_PAUSED
ST=/data/yschoi/gdna_p3exec_authority/runs/pct_cells.status; t0=$(date +%s)
own() { du -sbc /data/yschoi/gdna_fixedh_route/pct $K 2>/dev/null | tail -1 | cut -f1; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((2000 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(pgrep -f "python.*(PCT0|stagePCT/out/)" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((1800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now pct_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { pids=$(pgrep -f "python.*(PCT0|stagePCT/out/)" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now MONITOR 3 h LIMIT: PAUSED pids=[$pids]; not left unattended; report" | tee -a $L > $P; exit 0; }
  sleep 60
done
