#!/usr/bin/env bash
# FIXED-FNE TH025 pilot resource monitor (decision_fixed_w05_completed_fne_next_20261104 section 3). Metadata only, every 60 s: /home free MiB and
# this pilot's OWN footprint (its two run dirs live / moved, fixed_th025, its bundle). ALERT at free <= 4500 MiB or footprint >= 1800 MiB;
# PAUSE (SIGSTOP, reversible with SIGCONT, nothing deleted) of this pilot's own python processes (command line contains TH025_N9_s42) at
# free <= 4100 MiB or footprint >= 2000 MiB. Exits when runs/th025_cells.status exists (unique to this pilot) or after 3 h.
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFNE/fixed_th025; L=$K/out/monitor.log; A=$K/out/MONITOR_ALERT; P=$K/out/MONITOR_PAUSED
ST=/data/yschoi/gdna_p3exec_authority/runs/th025_cells.status; t0=$(date +%s)
own() { du -sbc /home/yschoi/gdna_textdiag/result/*TH025_N9_s42* /home/yschoi/GroundedDNA/result/*TH025_N9_s42* $K \
        /home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_th025_20261104 2>/dev/null | tail -1 | cut -f1; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((2000 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(pgrep -f "python.*TH025_N9_s42" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((1800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MiB=$((fk / 1024)) own_MiB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now th025_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 10800 ] && { echo "$now monitor timeout" >> $L; exit 0; }
  sleep 60
done
