#!/usr/bin/env bash
# (2026-12-08) Build stageEK/PINS_EK.txt once, on the frozen EK tree. Path set = every path of stageQR/PINS_QR.txt (source, caches,
# BU0 / QR command files, shared stage tools; hashes recomputed now) + tests/test_stage_ek.py + stageLRM/PINS_LRM.txt (gen_ek.py reads
# it) + the stage EK inputs (prereg, amendment, generator / checker / table / runner, this builder, cmds/*.cmd, validation/*.py,
# design/ probe + pre_change snapshot). Excluded: suite outputs, tmux records, __pycache__, out/. Refuses an existing PINS_EK.txt,
# a missing / dangling / non-regular path (a symlink is accepted when it resolves to a regular file: the HF hub snapshot entries of
# PINS_QR are links to blobs; sha256sum hashes the target, as in PINS_QR), a duplicate path or an empty list; writes a temporary file, verifies it with sha256sum --check, then
# renames. Any failure exits nonzero and leaves no PINS_EK.txt.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageEK
OUT=$L/PINS_EK.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_EK.XXXXXX")
LIST=$(mktemp "$L/.PINS_EK_paths.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST"' EXIT
awk '{print $2}' "$TD/stageQR/PINS_QR.txt" > "$LIST"
{
  echo /home/yschoi/gdna_textdiag/tests/test_stage_ek.py
  echo "$TD/stageLRM/PINS_LRM.txt"
  for f in PREREGISTRATION_EK.md AMENDMENT1_EK.md gen_ek.py check_ek.py table_ek.py run_ek.sh make_pins_ek.sh; do echo "$L/$f"; done
  find "$L/cmds" -maxdepth 1 -type f -name '*.cmd' | sort
  find "$L/validation" -maxdepth 1 -type f -name '*.py' | sort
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
