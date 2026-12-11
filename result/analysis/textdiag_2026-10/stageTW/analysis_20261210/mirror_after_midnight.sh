#!/usr/bin/env bash
# (2026-12-10 23:0x KST) Mirror stageTW (now with analysis_20261210/) once the date is 20261211: the destination name must carry the true
# date and worktree_mirror_20261210 is already taken. Re-points the single stageTW plan row (ADD) to worktree_mirror_20261211, checks that
# exactly that one line changed, then runs mirror_main_bundles_20261209.sh stageTW. Gives up after 600 checks of 10 s (~100 min). Exit = mirror exit status.
set -u -o pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PLAN=$TD/mirror_plan_20261209.tsv
NEWDST=/home/yschoi/GroundedDNA/result/analysis/textdiag_stageTW_20261210/worktree_mirror_20261211
for i in $(seq 1 600); do
  [ "$(date +%Y%m%d)" = 20261211 ] && break
  sleep 10
done
[ "$(date +%Y%m%d)" = 20261211 ] || { echo "date never reached 20261211"; exit 20; }
cp -- "$PLAN" "$PLAN.bak_20261211_twa" || exit 21
awk -F'\t' -v OFS='\t' -v d="$NEWDST" '$1=="stageTW"{$2="ADD"; $3=d} {print}' "$PLAN.bak_20261211_twa" > "$PLAN.tmp" || exit 22
nd=$(diff "$PLAN.bak_20261211_twa" "$PLAN.tmp" | grep -c '^[<>]')
[ "$nd" -eq 2 ] || { echo "plan diff lines $nd != 2"; rm -f "$PLAN.tmp"; exit 23; }
mv -- "$PLAN.tmp" "$PLAN" || exit 24
echo "plan row: $(grep -P '^stageTW\t' "$PLAN")"
echo "mirror start $(date '+%F %T %Z')"
timeout --kill-after=30 1800 bash "$TD/mirror_main_bundles_20261209.sh" stageTW
rc=$?
echo "mirror rc=$rc end $(date '+%F %T %Z')"
exit $rc
