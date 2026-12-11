#!/usr/bin/env bash
# T2-V1 resource monitor (decision_d1_completed_v1_conditional_20261105 section 3C; copy of the SGP monitor). Metadata only, every 60 s: /home free MiB and this pilot's OWN footprint (the /data v1 route + stageV1).
# ALERT at free <= 4500 MiB or footprint >= 1800 MiB. PAUSE (SIGSTOP, reversible with SIGCONT, nothing deleted) of this pilot's own python processes (command line containing
# V1C_N<e>_s42, V1CSMK1_s42, V1IDSMK1_s42 or stageV1/out/, which covers the two CURRENT decoder calls) at free <= 4100 MiB or footprint >= 2000 MiB. Exits when runs/v1_cells.status exists (unique to this pilot) or after 3 h.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV1; L=$K/out/monitor.log; A=$K/out/MONITOR_ALERT; P=$K/out/MONITOR_PAUSED
ST=/data/yschoi/gdna_p3exec_authority/runs/v1_cells.status; t0=$(date +%s)
own() { du -sbc /data/yschoi/gdna_fixedh_route/v1 $K 2>/dev/null | tail -1 | cut -f1; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((2000 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(pgrep -f "python.*(V1C_N[0-9]+_s42|V1CSMK1_s42|V1IDSMK1_s42|stageV1/out/)" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((1800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now v1_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "$now monitor timeout" >> $L; exit 0; }
  sleep 60
done
