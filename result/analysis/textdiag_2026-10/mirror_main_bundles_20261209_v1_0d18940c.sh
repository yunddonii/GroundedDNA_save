#!/usr/bin/env bash
# Mirror the text records and figures of worktree stage folders into the main tree's result/analysis bundles.
# Why: user order 2026-10-09 (every text-path stage has a bundle in /home/yschoi/GroundedDNA/result/analysis/);
# bundles stopped after 2026-11-04. Arrays/checkpoints stay at the source path. Sealed files are never opened.
# Usage: mirror_main_bundles_20261209.sh [one source folder]   (no argument = every row of the plan)
set -u -o pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
PLAN=$TD/mirror_plan_20261209.tsv
ONLY="${1:-}"
free=$(df --output=avail -k /home | tail -1)
if [ "$free" -lt $((21*1024*1024)) ]; then echo "REFUSE: /home free ${free} KB < 21 GiB"; exit 3; fi
HEAD=$(git -C /home/yschoi/gdna_textdiag rev-parse HEAD) || exit 4
STAMP=$(date '+%Y-%m-%d %H:%M:%S %Z')
EXTS="md txt json csv log sh py tsv cmd status out jsonl yaml png pdf svg html jpg"
FILTER=(--exclude='__pycache__/' --exclude='quarantine_unread/' --exclude='test_coco_refit_pds_q10.json' --include='*/')
for e in $EXTS; do FILTER+=(--include="*.$e"); done
FILTER+=(--exclude='*')
fail=0; done_n=0
while IFS=$'\t' read -r src kind dst; do
  [ -n "$ONLY" ] && [ "$src" != "$ONLY" ] && continue
  if [ -e "$dst" ]; then echo "REFUSE exists: $dst"; fail=1; continue; fi
  mkdir -p "$dst" || { echo "FAIL mkdir $dst"; fail=1; continue; }
  rsync -a --no-links --prune-empty-dirs "${FILTER[@]}" "$TD/$src/" "$dst/"; rc=$?
  if [ $rc -ne 0 ]; then echo "FAIL rsync rc=$rc $src"; fail=1; continue; fi
  pending=$(rsync -a --no-links --prune-empty-dirs --dry-run --itemize-changes "${FILTER[@]}" "$TD/$src/" "$dst/" | grep -vc '^\.d') 
  sealed=$(find "$dst" \( -name 'test_coco_refit_pds_q10.json' -o -name 'quarantine_unread' \) | wc -l)
  nf=$(find "$dst" -type f | wc -l); sz=$(du -sh "$dst" | cut -f1)
  if [ "$pending" -ne 0 ] || [ "$sealed" -ne 0 ]; then echo "FAIL verify $src pending=$pending sealed=$sealed"; fail=1; continue; fi
  cat > "$dst/MIRROR_README.md" <<RDM
# Mirror of worktree stage folder \`$src\`
- Source: \`$TD/$src/\` (worktree /home/yschoi/gdna_textdiag, branch text-diag-2026-09, HEAD $HEAD).
- Mirrored: $STAMP, by \`$TD/mirror_main_bundles_20261209.sh\` (user order 2026-10-09: every text-path stage has a bundle here).
- Copied: files ending in $EXTS ($nf files, $sz). Not copied: arrays, checkpoints and pickles (npy, npz, pt, pth, pkl, ...), symlinks, __pycache__. They stay at the source path.
- Never copied or opened (sealed): stageT/out/test_coco_refit_pds_q10.json, stageTA/out/quarantine_unread/.
- The source folder stays the git-tracked record; this is a copy made at the time above and is not updated automatically.
RDM
  echo "OK $kind $src -> $dst ($nf files, $sz)"; done_n=$((done_n+1))
done < "$PLAN"
echo "mirrored=$done_n fail=$fail"
exit $fail
