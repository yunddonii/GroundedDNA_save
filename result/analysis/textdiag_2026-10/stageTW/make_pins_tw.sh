#!/usr/bin/env bash
# (2026-12-10) Build stageTW/PINS_TW.txt once, on the frozen TR tree (derived from stageTR/make_pins_tr.sh). Path set (hashes computed now):
#   (a) every path of stageTR/PINS_TR.txt (source, caches, earlier command files and stage tools);
#   (b) the stage TW inputs: prereg, generator / checker / table / runner / chain / this builder, cmds/*.cmd, probe/*.py + run_probe_tw.sh,
#       sr/*.py + sr/*.sh + sr/*.diff (the SR manifest / PINS_TWSR do not exist yet; they are built in the chain and pinned by PINS_TWSR);
#   (c) the probe loader closure not already in (a): stageRA/router_probe.py (traced 12-10: 24 files, the other 22 are in PINS_TR);
#   (d) the SR inputs read before PINS_TWSR exists: stageBI/PINS_BI.json, stageSR/PINS_SR_attempt2_20261125.json, every source of
#       PINS_BI.json "sources" (current bytes), the stageBI stored BU0 codes + sidecars (bridge reference, 18 + 18) and the stageBI F2 score
#       JSONs (the BU0 cross-check input of tw_sr_results.py, 18);
#   (e) the BU0 base runs (9): run args.txt, log.csv, config.pt and, at P and L, epoch_ckpt/e<ep>/model_state_dict.pth + .runtime.json +
#       args.txt.
# A path listed in (b)-(e) that is already in (a) is kept once (counted, not an error). Excluded: out/, tmux records, __pycache__.
# Refuses an existing PINS_TW.txt, a missing / dangling / non-regular path, a duplicate path or an empty list; writes a temporary file,
# verifies it with sha256sum --check, then links it in place. Any failure exits nonzero and leaves no PINS_TW.txt.
set -euo pipefail
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10
L=$TD/stageTW
R=/home/yschoi/GroundedDNA/result
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
OUT=$L/PINS_TW.txt
[ -e "$OUT" ] && { echo "[pins] $OUT exists; refusing"; exit 2; }
TMP=$(mktemp "$L/.PINS_TW.XXXXXX")
LIST=$(mktemp "$L/.PINS_TW_paths.XXXXXX")
ADD=$(mktemp "$L/.PINS_TW_add.XXXXXX")
trap 'rm -f -- "$TMP" "$LIST" "$ADD"' EXIT
awk '{print $2}' "$TD/stageTR/PINS_TR.txt" > "$LIST"
{
  for f in PREREGISTRATION_TW.md gen_tw.py check_tw.py table_tw.py run_tw.sh chain_tw.sh make_pins_tw.sh; do echo "$L/$f"; done
  find "$L/cmds" -maxdepth 1 -type f -name '*.cmd' | sort
  find "$L/probe" -maxdepth 1 -type f \( -name '*.py' -o -name 'run_probe_tw.sh' \) | sort
  find "$L/sr" -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.diff' \) | sort
  echo "$TD/stageRA/router_probe.py"
  echo "$TD/stageBI/PINS_BI.json"
  echo "$TD/stageSR/PINS_SR_attempt2_20261125.json"
  "$PY" -I -c 'import json,sys; print("\n".join(sorted(json.load(open(sys.argv[1]))["sources"])))' "$TD/stageBI/PINS_BI.json"
  for ds in coco nus flickr; do
    case $ds in coco) P=044 ;; *) P=009 ;; esac
    for e in $P 059; do for s in 42 43 44; do
      echo "$TD/stageBI/out/codes/$ds/e$e/BU0_${ds}_s$s.npz"
      echo "$TD/stageBI/out/codes/$ds/e$e/BU0_${ds}_s$s.json"
      echo "$TD/stageBI/out/score/F2/$ds/e$e/${ds}_BU0TKE_vs_BU0_s$s.json"
    done; done
  done
  for f in td1_coco_V6c1fK64apG0PSLT10W15 td1_nus_V6fK64apG0PS td1_flickr_V6fK64apG0PS; do
    case $f in *coco*) P=044 ;; *) P=009 ;; esac
    for s in 42 43 44; do
      mapfile -t m < <(ls -d $R/*_${f}BU0_N59_s${s}+bs+64+e+60+proj_lr+0.001 2>/dev/null)
      [ ${#m[@]} -eq 1 ] || { echo "[pins] BU0 run dir for $f s$s: ${#m[@]}" >&2; exit 4; }
      d=${m[0]}
      echo "$d/args.txt"; echo "$d/log.csv"; echo "$d/config.pt"
      for e in $P 059; do
        echo "$d/epoch_ckpt/e$e/model_state_dict.pth"; echo "$d/epoch_ckpt/e$e/model_state_dict.pth.runtime.json"; echo "$d/epoch_ckpt/e$e/args.txt"
      done
    done
  done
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
echo "[pins] wrote $OUT: $N paths ($(awk 'END{print NR}' "$TD/stageTR/PINS_TR.txt") from PINS_TR, $NA added of which $KEPT already in PINS_TR), sha256 $(sha256sum "$OUT" | cut -c1-64)"
