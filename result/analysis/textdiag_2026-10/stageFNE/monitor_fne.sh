#!/usr/bin/env bash
# FNE-LEO external resource monitor (2026-11-03; review_fne_launch_20261103 "Resources"). Metadata only: every 60 s logs /home free space and
# the on-disk footprint of this screen's OWN outputs (live + moved run dirs, smoke dirs, stageFNE, bundle, scratch mutants; /tmp is the same
# filesystem). ALERT file when free <= 4.5 GB or own footprint >= 1.8 GB. PAUSE (SIGSTOP of this screen's own python processes, i.e. the
# FNELEO trainers / scorers; reversible with SIGCONT, nothing deleted) when free <= 4.1 GB or footprint >= 2.0 GB. Never deletes anything.
# Exits when /data/yschoi/gdna_p3exec_authority/runs/fne_cells.status exists, or after 5 h.
set -u
O=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageFNE; L=$O/out/monitor.log; A=$O/out/MONITOR_ALERT; P=$O/out/MONITOR_PAUSED
ST=/data/yschoi/gdna_p3exec_authority/runs/fne_cells.status; t0=$(date +%s)
own() { du -sbc /home/yschoi/gdna_textdiag/result/*FNELEO* /home/yschoi/GroundedDNA/result/*FNELEO* /home/yschoi/GroundedDNA/result/*FNEP*SMK1* \
        $O /home/yschoi/GroundedDNA/result/analysis/textdiag_stageFNE_leo_20261103 \
        /tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/fne_mutants 2>/dev/null | tail -1 | cut -f1; }
while :; do
  fk=$(df -k --output=avail /home | tail -1); ob=$(own); now=$(date '+%F %T')
  echo "$now free_MB=$((fk / 1024)) own_MB=$((ob / 1048576))" >> $L
  if [ "$fk" -le $((4100 * 1024)) ] || [ "$ob" -ge $((2000 * 1048576)) ]; then
    if [ ! -e $P ]; then pids=$(pgrep -f "python.*FNELEO" | tr '\n' ' '); [ -n "$pids" ] && kill -STOP $pids; echo "$now PAUSED pids=[$pids] free_MB=$((fk / 1024)) own_MB=$((ob / 1048576))" | tee -a $L > $P; fi
  elif [ "$fk" -le $((4500 * 1024)) ] || [ "$ob" -ge $((1800 * 1048576)) ]; then
    [ -e $A ] || echo "$now ALERT free_MB=$((fk / 1024)) own_MB=$((ob / 1048576))" | tee -a $L > $A
  fi
  [ -s $ST ] && { echo "$now fne_cells finished; monitor exits" >> $L; exit 0; }
  [ $(( $(date +%s) - t0 )) -gt 18000 ] && { echo "$now monitor timeout" >> $L; exit 0; }
  sleep 60
done
