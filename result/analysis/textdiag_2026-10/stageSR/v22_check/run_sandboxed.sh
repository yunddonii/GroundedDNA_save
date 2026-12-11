#!/bin/bash
# Run "$@" in bubblewrap with every dataset/*/setting1/test.txt and database.txt replaced by an unreadable (mode 000) empty file,
# network unshared. The rest of the host file system is the host's. Exit status = the command's exit status (90/91 = setup failure).
set -u
DSROOT=/home/yschoi/GroundedDNA/dataset
BLKDIR=$(mktemp -d /tmp/claude-1003/s/188552557628/scratchpad/blk.XXXXXX) || exit 90
BLK="$BLKDIR/blocked_000"
: > "$BLK" && chmod 000 "$BLK" || exit 90
args=(--bind / / --dev /dev --proc /proc --unshare-net --die-with-parent)
for ds in MSCOCO NUSWIDE Flickr25k; do
  for f in test.txt database.txt; do
    p="$DSROOT/$ds/setting1/$f"
    [ -f "$p" ] && [ ! -L "$p" ] || { echo "run_sandboxed: not a regular file: $p" >&2; rm -rf "$BLKDIR"; exit 91; }
    args+=(--ro-bind "$BLK" "$p")
  done
done
bwrap "${args[@]}" -- "$@"
rc=$?
chmod 600 "$BLK"; rm -rf "$BLKDIR"
exit $rc
