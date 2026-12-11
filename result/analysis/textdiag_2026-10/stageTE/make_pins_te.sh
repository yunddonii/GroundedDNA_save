#!/usr/bin/env bash
# (2026-12-12) Build stageTE/PINS_TE.txt once, on the frozen TR tree (derived from stageTF/make_pins_tf.sh v3, diff kept in
# make_pins_te_vs_tf.diff). Path set (hashes computed now):
#   (a) every path of stageTF/PINS_TF.txt (source, caches, stage-TR / TW / TF tools and inputs, the BU0 base runs at P and L, the SR v2.2
#       files, the stage-TW SR inputs: BU0 / BU0TW codes + sidecars, TW results, Q2 rescore, TABLE_TW, PROBE_TW, PINS_TWSR, run_tw_sr.log);
#   (b) the stage TE inputs: prereg, generator / checker / table / runner / chain / this builder, their diffs, cmds/*.cmd, precheck/*,
#       sr/*.py + sr/*.sh + sr/*.diff + sr/precheck/* (the SR manifest / PINS_TESR do not exist yet; built in the chain, pinned by PINS_TESR);
#   (c) the stage-TF result references read by te_results.py / the package: stageTF/PINS_TF.txt itself, TF_RESULTS_20261211.json / .md,
#       out/table/TABLE_TF.json / .md, out/cells/CELLS_OK.json.
# A path listed in (b)-(c) that is already in (a) is kept once (counted, not an error). Excluded: out/, tmux records, __pycache__.
# Refuses an existing PINS_TE.txt, a missing / dangling / non-regular path, a duplicate path or an empty list; writes a temporary file,
# verifies it with sha256sum --check, then links it in place. Any failure exits nonzero and leaves no PINS_TE.txt.
# AMEND1 (2026-12-12, PREREGISTRATION_TE_AMEND1.md A6): the explicit list also names PREREGISTRATION_TE_AMEND1.md and
# make_pins_te_amend1_vs_pre.diff; nothing else changed. Pre-AMEND1 copy: v1_preserved/make_pins_te_pre_amend1_8e82bba7.sh.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTE
F=$TD/stageTF
OUT=$L/PINS_TE.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_TE.XXXXXX")
LIST=$(mktemp "$L/.PINS_TE_paths.XXXXXX")
ADD=$(mktemp "$L/.PINS_TE_add.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST" "$ADD"' EXIT
( cd / && sha256sum --check --strict --quiet "$F/PINS_TF.txt" ) || { echo "[pins] stageTF/PINS_TF.txt does not verify; refusing"; exit 8; }
awk '{print $2}' "$F/PINS_TF.txt" > "$LIST"
{
  for f in PREREGISTRATION_TE.md gen_te.py gen_te_vs_tf.diff check_te.py check_te_vs_tf.diff table_te.py table_te_vs_tf.diff run_te.sh \
           run_te_vs_tf.diff chain_te.sh chain_te_vs_tf.diff make_pins_te.sh make_pins_te_vs_tf.diff \
           PREREGISTRATION_TE_AMEND1.md make_pins_te_amend1_vs_pre.diff; do
    echo "$L/$f"
  done
  find "$L/cmds" -maxdepth 1 -type f -name '*.cmd' | sort
  find "$L/precheck" -maxdepth 1 -type f \( -name '*.py' -o -name '*.out' -o -name '*.sh' \) | sort
  find "$L/sr" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.diff' \) | sort
  find "$L/sr/precheck" -maxdepth 1 -type f \( -name '*.py' -o -name '*.out' -o -name '*.sh' \) | sort
  echo "$F/PINS_TF.txt"
  echo "$F/sr/TF_RESULTS_20261211.json"
  echo "$F/sr/TF_RESULTS_20261211.md"
  echo "$F/out/table/TABLE_TF.json"
  echo "$F/out/table/TABLE_TF.md"
  echo "$F/out/cells/CELLS_OK.json"
} > "$ADD"
NA=$(wc -l < "$ADD"); UA=$(sort -u "$ADD" | wc -l)
[ "$NA" = "$UA" ] || { echo "[pins] duplicate paths inside the added list ($NA lines, $UA unique)"; exit 3; }
KEPT=$(sort "$LIST" | comm -12 - <(sort "$ADD") | wc -l)
sort "$ADD" | comm -13 <(sort "$LIST") - >> "$LIST"
N=$(wc -l < "$LIST"); U=$(sort -u "$LIST" | wc -l)
[ "$N" -gt 0 ] && [ "$N" = "$U" ] || { echo "[pins] empty list or duplicate paths ($N lines, $U unique)"; exit 3; }
while IFS= read -r p; do [ -f "$p" ] || { echo "[pins] missing, dangling or not a regular file: $p"; exit 4; }; done < "$LIST"
xargs -d '\n' sha256sum -- < "$LIST" > "$TMP"
[ "$(wc -l < "$TMP")" = "$N" ] || { echo "[pins] hash count differs from the path count"; exit 5; }
( cd / && sha256sum --check --strict --quiet "$TMP" ) || { echo "[pins] verification of the new list failed"; exit 6; }
ln "$TMP" "$OUT" || { echo "[pins] could not place $OUT"; exit 7; }
echo "[pins] wrote $OUT: $N paths ($(awk 'END{print NR}' "$F/PINS_TF.txt") from PINS_TF, $NA added of which $KEPT already in PINS_TF), sha256 $(sha256sum "$OUT" | cut -c1-64)"
