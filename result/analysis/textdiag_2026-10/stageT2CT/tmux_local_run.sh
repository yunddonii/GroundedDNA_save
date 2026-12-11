#!/usr/bin/env bash
# (2026-11-29; v2 after supervision 68 G1-LOCAL-CMD-WRITE) Local stand-in for /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh while
# /data returns Input/output error (16:03 KST). Same record layout: $GDNA_TMUX_STATE_DIR/<name>.cmd / .log (TMUX_RUN_START / _CMD / _RC /
# _SECONDS / _END) / .status (rc= seconds= end=, lowercase rc=). Used for CPU development runs only so far; whether it may launch a real
# gate is decided at the final review. Usage: GDNA_TMUX_STATE_DIR=<dir> tmux_local_run.sh <session> <command...>
# v2: the command file is written to a temporary file in the state directory, read back with the shell builtin and compared with the
# intended bytes, made executable, then linked EXCLUSIVELY to <name>.cmd (ln fails if it exists) -- only then is tmux called and STARTED
# printed. Any failure (missing / unwritable state dir, empty or partial write, verification mismatch, chmod, an existing record, tmux
# failure) exits nonzero before tmux is called (or, for a tmux failure, without STARTED). Existing records are never overwritten.
set -u
SD=${GDNA_TMUX_STATE_DIR:-}; NAME=${1:-}
[ -n "$SD" ] && [ -n "$NAME" ] || { echo "usage: GDNA_TMUX_STATE_DIR=<dir> tmux_local_run.sh <session> <command...>"; exit 2; }
shift
[ $# -ge 1 ] || { echo "no command"; exit 2; }
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad session name"; exit 2; }
[ -d "$SD" ] && [ -w "$SD" ] || { echo "state dir $SD missing or not writable"; exit 3; }
tmux has-session -t "=$NAME" 2>/dev/null && { echo "tmux session $NAME exists"; exit 4; }
for x in cmd log status; do [ -e "$SD/$NAME.$x" ] && { echo "$SD/$NAME.$x exists"; exit 4; }; done
CONTENT="#!/usr/bin/env bash
set -uo pipefail
$(printf '%q ' "$@")
"
TMP=$(mktemp "$SD/.$NAME.cmd.XXXXXX") || { echo "cannot create a temporary file in $SD"; exit 3; }
cleanup() { rm -f -- "$TMP"; }
printf '%s' "$CONTENT" | cat > "$TMP" || { echo "writing the command file failed"; cleanup; exit 3; }
GOT=""; IFS= read -r -d '' GOT < "$TMP"
[ "$GOT" = "$CONTENT" ] || { echo "command file verification failed (empty or partial write)"; cleanup; exit 3; }
chmod +x "$TMP" || { echo "chmod failed"; cleanup; exit 3; }
ln -- "$TMP" "$SD/$NAME.cmd" 2>/dev/null || { echo "$SD/$NAME.cmd exists or cannot be created; not overwritten"; cleanup; exit 4; }
rm -f -- "$TMP"
GOT=""; IFS= read -r -d '' GOT < "$SD/$NAME.cmd"
[ "$GOT" = "$CONTENT" ] || { echo "final command file differs from the intended bytes"; exit 3; }
tmux new-session -d -s "$NAME" "bash -c 's=\$(date +%s); echo \"TMUX_RUN_START=\$(date \"+%F %T\")  SESSION=$NAME\"; echo \"TMUX_RUN_CMD=\$(tail -1 $SD/$NAME.cmd)\"; bash $SD/$NAME.cmd; rc=\$?; e=\$(date +%s); echo TMUX_RUN_RC=\$rc; echo TMUX_RUN_SECONDS=\$((e-s)); echo \"TMUX_RUN_END=\$(date \"+%F %T\")\"; printf \"rc=%s\\nseconds=%s\\nend=%s\\n\" \$rc \$((e-s)) \"\$(date \"+%F %T\")\" > $SD/$NAME.status' > $SD/$NAME.log 2>&1" \
  || { echo "tmux new-session failed (command file kept: $SD/$NAME.cmd)"; exit 5; }
echo "STARTED tmux session '$NAME' (local wrapper v2)"; echo "  log    : $SD/$NAME.log"; echo "  status : $SD/$NAME.status   (written when it exits)"
