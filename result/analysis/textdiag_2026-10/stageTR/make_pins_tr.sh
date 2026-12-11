#!/usr/bin/env bash
# (2026-12-09) Build stageTR/PINS_TR.txt once, on the frozen TR tree (derived from stageTK/make_pins_tk.sh). Path set = every path of
# stageTK/PINS_TK.txt (source, caches, BU0 / QR / EK / TK command files and stage tools; hashes recomputed now) + tests/test_stage_tr.py
# + the stage TR inputs (prereg, generator / checker / table / runner, this builder, cmds/*.cmd, validation/*.py, report/*.py, design/ pre-fix copies). Excluded: suite outputs, tmux records, __pycache__,
# out/. Refuses an existing PINS_TR.txt, a missing / dangling / non-regular path (a symlink is accepted when it resolves to a regular
# file, as in PINS_EK), a duplicate path or an empty list; writes a temporary file, verifies it with sha256sum --check, then links it in
# place. Any failure exits nonzero and leaves no PINS_TR.txt.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTR
OUT=$L/PINS_TR.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_TR.XXXXXX")
LIST=$(mktemp "$L/.PINS_TR_paths.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST"' EXIT
awk '{print $2}' "$TD/stageTK/PINS_TK.txt" > "$LIST"
{
  echo /home/yschoi/gdna_textdiag/tests/test_stage_tr.py
  for f in PREREGISTRATION_TR.md gen_tr.py check_tr.py table_tr.py run_tr.sh make_pins_tr.sh; do echo "$L/$f"; done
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
