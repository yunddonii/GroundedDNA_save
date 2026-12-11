#!/usr/bin/env bash
# (2026-12-09) Build stageTK/PINS_TK.txt once, on the frozen TK tree. Path set = every path of stageEK/PINS_EK.txt (source, caches, BU0 /
# QR / EK command files, shared stage tools; hashes recomputed now) + tests/test_stage_tk.py + the stage TK inputs (prereg, generator /
# checker / table / runner, amendment 1, this builder, cmds/*.cmd, validation/*.py, report/*.py, design/ pre-fix copies). Excluded: suite outputs, tmux records, __pycache__,
# out/. Refuses an existing PINS_TK.txt, a missing / dangling / non-regular path (a symlink is accepted when it resolves to a regular
# file, as in PINS_EK), a duplicate path or an empty list; writes a temporary file, verifies it with sha256sum --check, then links it in
# place. Any failure exits nonzero and leaves no PINS_TK.txt.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTK
OUT=$L/PINS_TK.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_TK.XXXXXX")
LIST=$(mktemp "$L/.PINS_TK_paths.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST"' EXIT
awk '{print $2}' "$TD/stageEK/PINS_EK.txt" > "$LIST"
{
  echo /home/yschoi/gdna_textdiag/tests/test_stage_tk.py
  for f in PREREGISTRATION_TK.md AMENDMENT1_TK.md gen_tk.py check_tk.py table_tk.py run_tk.sh make_pins_tk.sh; do echo "$L/$f"; done
  find "$L/cmds" -maxdepth 1 -type f -name '*.cmd' | sort
  find "$L/validation" -maxdepth 1 -type f -name '*.py' | sort
  find "$L/report" -maxdepth 1 -type f -name '*.py' | sort
  find "$L/design" -type f ! -path '*/__pycache__/*' | sort
} >> "$LIST"
N=$(wc -l < "$LIST"); U=$(sort -u "$LIST" | wc -l)
[ "$N" -gt 0 ] && [ "$N" = "$U" ] || { echo "[pins] empty list or duplicate paths ($N lines, $U unique)"; exit 3; }
while IFS= read -r p; do [ -f "$p" ] || { echo "[pins] missing, dangling or not a regular file: $p"; exit 4; }; done < "$LIST"
xargs -d '\n' sha256sum -- < "$LIST" > "$TMP"
[ "$(wc -l < "$TMP")" = "$N" ] || { echo "[pins] hash count differs from the path count"; exit 5; }
( cd / && sha256sum --check --strict --quiet "$TMP" ) || { echo "[pins] verification of the new list failed"; exit 6; }
ln "$TMP" "$OUT" || { echo "[pins] could not place $OUT"; exit 7; }
echo "[pins] wrote $OUT: $N paths, sha256 $(sha256sum "$OUT" | cut -c1-64)"
