#!/usr/bin/env bash
# PCR resource monitor (copy of the PCT monitor; own alert 2800 / pause 3200 MiB on the /data route; /home thresholds unchanged). Metadata only, every 60 s: /home free MiB and this pilot's OWN footprint (the /data pcr route + stagePCR).
# ALERT at free <= 4500 MiB or footprint >= 2800 MiB. PAUSE (SIGSTOP, reversible with SIGCONT, nothing deleted) of this pilot's own python processes (command line containing
# PCT0 s43 / s44 tags or stagePCR/out/) at free <= 4100 MiB or footprint >= 3200 MiB. Exits when runs/pcr_cells.status exists (unique to this pilot) or after 3 h.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCR; L=$K/out/monitor.log; A=$K/out/MONITOR_ALERT; P=$K/out/MONITOR_PAUSED
ST=/data/yschoi/gdna_p3exec_authority/runs/pcr_cells.status; t0=$(date +%s)
own() { du -sbc /data/yschoi/gdna_fixedh_route/pcr $K 2>/dev/null | tail -1 | cut -f1; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((3200 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(pgrep -f "python.*(PCT0_N[0-9]+_s4[34]|stagePCR/out/)" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((2800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now pcr_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { pids=$(pgrep -f "python.*(PCT0_N[0-9]+_s4[34]|stagePCR/out/)" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now MONITOR 3 h LIMIT: PAUSED pids=[$pids]; not left unattended; report" | tee -a $L > $P; exit 0; }
  sleep 60
done
