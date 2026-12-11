#!/usr/bin/env bash
# Mirror the text records and figures of ONE worktree stage folder into the main tree's result/analysis bundles.
# Why: user order 2026-10-09 (every text-path stage has a bundle in /home/yschoi/GroundedDNA/result/analysis/).
#
# v3 (2026-12-10, supervision TW_followup_supervision_20261210.json): the ADD destination name may carry an optional _HHMMSS
# (worktree_mirror_YYYYMMDD[_HHMMSS]) so a stage can be mirrored twice on one date; nothing else changed. v2 (8000f006) is kept
# byte-identical as mirror_main_bundles_20261209_v2_8000f006.sh.
# v2 (2026-12-09, after the supervision-88 review): single source only; the plan row, the source and the destination are
# validated before any write; every step's exit status is checked; OK is printed only after the README is written and read
# back. v1 (0d18940c) is kept unchanged as mirror_main_bundles_20261209_v1_0d18940c.sh. The full-plan wrapper
# mirror_20261209_tmux/run_all.sh was a one-off run (2026-12-09 02:16:56-02:17:17 KST) and is not to be rerun: it would refuse
# every existing destination on purpose.
#
# Usage (once per finished stage): add exactly one row "<source folder><TAB><NEW|ADD><TAB><destination>" to
# mirror_plan_20261209.tsv, then run
#     mirror_main_bundles_20261209.sh <source folder>
#   NEW destination: <MA>/textdiag_<source folder>[_<YYYYMMDD>]           (directly under <MA>)
#   ADD destination: <MA>/<existing textdiag_* bundle>/worktree_mirror_<YYYYMMDD>[_<HHMMSS>]   (v3: optional time)
# What the check covers: rsync copy rc 0, an rsync quick-check dry run (size and mtime, no --checksum) listing no pending
# file, no sealed name in the destination, and a file count. It is not a byte-for-byte comparison.
# Exit: 0 OK | 2 usage, plan, source or destination refused (nothing written) | 3 disk | 4 git/date | 5 mkdir | 6 copy |
#       7 verify dry run | 8 pending file or sealed name | 9 count/size | 10 README. A failed destination is left in place.
# Test hooks, unset in production: MIRROR_TD, MIRROR_MA, MIRROR_PLAN, MIRROR_WT.
set -u -o pipefail
TD=${MIRROR_TD:-/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10}
MA=${MIRROR_MA:-/home/yschoi/GroundedDNA/result/analysis}
PLAN=${MIRROR_PLAN:-$TD/mirror_plan_20261209.tsv}
WT=${MIRROR_WT:-/home/yschoi/gdna_textdiag}
MIN_FREE_KB=$((20*1024*1024))
die() { echo "FAIL($1) $2"; exit "$1"; }

# ---- validation (no write before this block passes) ----
[ $# -eq 1 ] || die 2 "usage: mirror_main_bundles_20261209.sh <source folder>"
src=$1
[[ "$src" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] && [ "$src" != "__pycache__" ] || die 2 "unsupported source name: $src"
for r in "$TD" "$MA"; do
  [ -d "$r" ] && [ ! -L "$r" ] || die 2 "root missing or a symlink: $r"
  [ "$(realpath -e -- "$r")" = "$r" ] || die 2 "root reached through a symlink: $r"
done
[ -f "$PLAN" ] && [ -r "$PLAN" ] || die 2 "plan not readable: $PLAN"
bad=$(awk -F'\t' 'NF!=3 || $1=="" || $2=="" || $3=="" {print NR}' "$PLAN") || die 2 "plan read failed"
[ -z "$bad" ] || die 2 "plan rows without exactly 3 non-empty tab fields: $(echo $bad)"
dups=$(cut -f1 "$PLAN" | sort | uniq -d) || die 2 "plan read failed"
[ -z "$dups" ] || die 2 "duplicate source rows in the plan: $(echo $dups)"
row=$(awk -F'\t' -v s="$src" '$1==s' "$PLAN") || die 2 "plan read failed"
[ -n "$row" ] || die 2 "no plan row for source: $src"
IFS=$'\t' read -r _ kind dst <<< "$row" || die 2 "plan row read failed"
s="$TD/$src"
[ -d "$s" ] && [ ! -L "$s" ] || die 2 "source folder missing or a symlink: $s"
[ "$(realpath -e -- "$s")" = "$s" ] || die 2 "source reached through a symlink: $s"
case "$dst" in /*) ;; *) die 2 "destination not absolute: $dst" ;; esac
case "$dst" in *//*|*/./*|*/../*|*/.|*/..|*/) die 2 "destination not normalized: $dst" ;; esac
[ ! -e "$dst" ] && [ ! -L "$dst" ] || die 2 "destination exists: $dst"
parent=$(dirname -- "$dst"); base=$(basename -- "$dst")
case "$kind" in
  NEW) [ "$parent" = "$MA" ] || die 2 "NEW destination is not directly under $MA: $dst"
       [[ "$base" == "textdiag_$src" || "$base" =~ ^textdiag_"$src"_[0-9]{8}$ ]] || die 2 "NEW destination name: $base" ;;
  ADD) [ "$(dirname -- "$parent")" = "$MA" ] || die 2 "ADD destination is not inside a bundle under $MA: $dst"
       [[ "$(basename -- "$parent")" =~ ^textdiag_[A-Za-z0-9_-]+$ ]] || die 2 "ADD parent is not a textdiag bundle: $parent"
       [[ "$base" =~ ^worktree_mirror_[0-9]{8}(_[0-9]{6})?$ ]] || die 2 "ADD destination name: $base" ;;
  *) die 2 "unsupported kind: $kind" ;;
esac
[ -d "$parent" ] && [ ! -L "$parent" ] || die 2 "destination parent missing or a symlink: $parent"
[ "$(realpath -e -- "$parent")" = "$parent" ] || die 2 "destination parent reached through a symlink: $parent"
free=$(df --output=avail -k -- "$MA" | tail -n 1) || die 3 "df failed"
free=${free// /}
[[ "$free" =~ ^[0-9]+$ ]] || die 3 "df output is not a number: $free"
[ "$free" -ge "$MIN_FREE_KB" ] || die 3 "free $free KB < 20 GiB"
HEAD=$(git -C "$WT" rev-parse HEAD) || die 4 "git rev-parse failed"
[[ "$HEAD" =~ ^[0-9a-f]{40}$ ]] || die 4 "bad HEAD: $HEAD"
STAMP=$(date '+%Y-%m-%d %H:%M:%S %Z') || die 4 "date failed"
EXTS="md txt json csv log sh py tsv cmd status out jsonl yaml png pdf svg html jpg"
FILTER=(--exclude='__pycache__/' --exclude='quarantine_unread/' --exclude='test_coco_refit_pds_q10.json' --include='*/')
for e in $EXTS; do FILTER+=(--include="*.$e"); done
FILTER+=(--exclude='*')

# ---- writes ----
mkdir -- "$dst" || die 5 "mkdir failed: $dst"
rsync -a --no-links --prune-empty-dirs "${FILTER[@]}" "$s/" "$dst/" || die 6 "rsync copy rc=$? $src -> $dst (left in place)"
out=$(rsync -a --no-links --prune-empty-dirs --dry-run --itemize-changes "${FILTER[@]}" "$s/" "$dst/"); vrc=$?
[ "$vrc" -eq 0 ] || die 7 "verify dry run rc=$vrc for $src (destination left in place)"
if [ -z "$out" ]; then
  pending=0
else
  pending=$(printf '%s\n' "$out" | grep -vc '^\.d'); grc=$?
  [ "$grc" -le 1 ] || die 7 "grep on the dry-run list failed rc=$grc"
fi
[ "$pending" -eq 0 ] || die 8 "verify dry run lists $pending pending entries for $src"
sealed=$(find "$dst" \( -name 'test_coco_refit_pds_q10.json' -o -name 'quarantine_unread' \) -print | wc -l) || die 9 "find (sealed names) failed"
[ "$sealed" -eq 0 ] || die 8 "sealed name inside $dst"
nf=$(find "$dst" -type f -print | wc -l) || die 9 "find (file count) failed"
sz=$(du -sh -- "$dst" | cut -f1) || die 9 "du failed"
[[ "$nf" =~ ^[0-9]+$ ]] && [ -n "$sz" ] || die 9 "bad count or size: nf=$nf sz=$sz"
readme="$dst/MIRROR_README.md"
cat > "$readme" <<RDM || die 10 "README write failed: $readme"
# Mirror of worktree stage folder \`$src\`
- Source: \`$s/\` (worktree $WT, branch text-diag-2026-09, HEAD $HEAD).
- Mirrored: $STAMP, by \`$TD/mirror_main_bundles_20261209.sh\` v2 (user order 2026-10-09: every text-path stage has a bundle here).
- Copied: files ending in $EXTS ($nf files before this README, $sz). Not copied: arrays, checkpoints and pickles (npy, npz, pt, pth, pkl, ...), symlinks, __pycache__. They stay at the source path.
- Check: rsync copy rc 0 and an rsync quick-check dry run (size and mtime, no checksum) listing no pending file. Not a byte-for-byte comparison.
- Never copied or opened (sealed): stageT/out/test_coco_refit_pds_q10.json, stageTA/out/quarantine_unread/.
- The source folder stays the git-tracked record; this is a copy made at the time above and is not updated automatically.
RDM
grep -qF -- "- Source: \`$s/\`" "$readme" || die 10 "README read-back failed: $readme"
echo "OK $kind $src -> $dst ($nf files before the README, $sz)"
exit 0
