#!/usr/bin/env bash
# Run the mirror for every plan row except review_20261209 (already mirrored by the smoke at 02:16 KST). Exit 1 if any row fails.
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
rc=0
for s in $(cut -f1 "$TD/mirror_plan_20261209.tsv" | grep -vx review_20261209); do
  timeout 600 "$TD/mirror_main_bundles_20261209.sh" "$s" || rc=1
done
echo "ALL_DONE rc=$rc"
exit $rc
