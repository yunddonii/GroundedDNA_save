#!/usr/bin/env bash
# (2026-12-11) Build stageTF/PINS_TF.txt once, on the frozen TR tree (derived from stageTW/make_pins_tw.sh). Path set (hashes computed now):
#   (a) every path of stageTW/PINS_TW.txt (source, caches, stage-TR / TW tools and inputs, the BU0 base runs at P and L);
#   (b) the stage TF inputs: prereg, generator / checker / table / runner / chain / this builder, their diffs, cmds/*.cmd, precheck/*,
#       sr/*.py + sr/*.sh + sr/*.diff + sr/precheck/* (the SR manifest / PINS_TFSR do not exist yet; built in the chain, pinned by PINS_TFSR);
#   (c) the SR v2.2 files: stageSR/sr_score_v22.py, sr_axes_v22.py, sr_contract_v22.py, v22_check/run_sandboxed.sh;
#   (d) the stage-TW SR inputs read before PINS_TFSR exists: the stored BU0 codes + sidecars (bridge, 18 + 18), the BU0TW codes + sidecars
#       (reference, 18 + 18), TW_SR_RESULTS_20261210.json, the Q2 rescore JSON, TABLE_TW.json, PROBE_TW.json, PINS_TWSR.json / .txt,
#       run_tw_sr.log (the v2.2 train-admission evidence);
# A path listed in (b)-(d) that is already in (a) is kept once (counted, not an error). Excluded: out/, tmux records, __pycache__, disk/,
# v1_preserved/ and sr/v1_preserved/ (superseded copies, kept for the record).
# v2 (2026-12-11, PREREGISTRATION_TF_AMEND1.md): adds PREREGISTRATION_TF_AMEND1.md to (b); v1 kept as v1_preserved/make_pins_tf_v1_d274afb7.sh.
# v3 (2026-12-11, PREREGISTRATION_TF_AMEND2.md, after the smoke check FAIL): adds to (b) PREREGISTRATION_TF_AMEND2.md, smoke_recheck_v2.sh,
#   chain_tf_cont.sh and the AMEND2 diffs (checker, runner, continuation chain, this builder); precheck_amend2.py / .out come in through
#   the precheck find. The gate record out/smoke_recheck_v2/SMOKE_OK_v2.json stays outside (out/ excluded), so it is not pinned by the PIN
#   it names. v2 kept as v1_preserved/make_pins_tf_pre_amend2_c2c28c1c.sh; the v2 PIN (2ab7e622) is kept as PINS_TF_v5_2ab7e622.txt.
# Refuses an existing PINS_TF.txt, a missing / dangling / non-regular path, a duplicate path or an empty list; writes a temporary file,
# verifies it with sha256sum --check, then links it in place. Any failure exits nonzero and leaves no PINS_TF.txt.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTF
OUT=$L/PINS_TF.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_TF.XXXXXX")
LIST=$(mktemp "$L/.PINS_TF_paths.XXXXXX")
ADD=$(mktemp "$L/.PINS_TF_add.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST" "$ADD"' EXIT
awk '{print $2}' "$TD/stageTW/PINS_TW.txt" > "$LIST"
{
  for f in PREREGISTRATION_TF.md PREREGISTRATION_TF_AMEND1.md gen_tf.py check_tf.py check_tf_vs_tw.diff table_tf.py table_tf_vs_tw.diff run_tf.sh \
           run_tf_vs_tw.diff chain_tf.sh chain_tf_vs_tw.diff make_pins_tf.sh make_pins_tf_vs_tw.diff \
           PREREGISTRATION_TF_AMEND2.md smoke_recheck_v2.sh chain_tf_cont.sh check_tf_amend2_vs_pre.diff run_tf_amend2_vs_pre.diff \
           chain_tf_cont_vs_chain_tf.diff make_pins_tf_amend2_vs_pre.diff; do
    echo "$L/$f"
  done
  find "$L/cmds" -maxdepth 1 -type f -name '*.cmd' | sort
  find "$L/precheck" -maxdepth 1 -type f \( -name '*.py' -o -name '*.out' \) | sort
  find "$L/sr" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.diff' \) | sort
  find "$L/sr/precheck" -maxdepth 1 -type f \( -name '*.py' -o -name '*.out' \) | sort
  for f in sr_score_v22.py sr_axes_v22.py sr_contract_v22.py v22_check/run_sandboxed.sh; do echo "$TD/stageSR/$f"; done
  for ds in coco nus flickr; do
    case $ds in coco) P=044 ;; *) P=009 ;; esac
    for e in $P 059; do for a in BU0 BU0TW; do for s in 42 43 44; do
      echo "$TD/stageTW/sr/out/codes/$ds/e$e/${a}_${ds}_s$s.npz"
      echo "$TD/stageTW/sr/out/codes/$ds/e$e/${a}_${ds}_s$s.json"
    done; done; done
  done
  echo "$TD/stageTW/sr/TW_SR_RESULTS_20261210.json"
  echo "$TD/stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json"
  echo "$TD/stageTW/out/table/TABLE_TW.json"
  echo "$TD/stageTW/out/probe_table/PROBE_TW.json"
  echo "$TD/stageTW/sr/PINS_TWSR.json"
  echo "$TD/stageTW/sr/PINS_TWSR.txt"
  echo "$TD/stageTW/sr/run_tw_sr.log"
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
echo "[pins] wrote $OUT: $N paths ($(awk 'END{print NR}' "$TD/stageTW/PINS_TW.txt") from PINS_TW, $NA added of which $KEPT already in PINS_TW), sha256 $(sha256sum "$OUT" | cut -c1-64)"
