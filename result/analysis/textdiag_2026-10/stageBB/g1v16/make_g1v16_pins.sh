#!/usr/bin/env bash
# Writes stageBB/g1v16/PINS_G1V16.txt ONCE (sha256sum format): every entry of stageBB/PINS_BB_VTB2.txt (193: the traced trainer / entry /
# compact_save / scorer / cache set of the last training on the CURRENT tree, verified unchanged first) + stageBB/PINS_BB_VB2.txt (the
# reference smoke's pin) + the reference command + check_bb.py + POST_APPLY_SHA256.txt + the reused G1V15 tools (check_g1v15.py,
# refpin_gate.py, optimizer_order_check.py + child + result) + this stage's files incl. G1V16_MANIFEST.json (make it first).
# Refuses to overwrite; a hashing failure or a changed VTB2-pinned file leaves no PINS file (tmp -> rename only on success).
set -euo pipefail
BB=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB; G=$BB/g1v16; P=$G/PINS_G1V16.txt
DEV=/home/yschoi/gdna_bb_dev/db_text_suffix_20261125; T=$DEV/tools
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ -f $G/G1V16_MANIFEST.json ] || { echo "no G1V16_MANIFEST.json"; exit 1; }
( cd $BB && sha256sum -c --quiet PINS_BB_VTB2.txt ) || { echo "a PINS_BB_VTB2 entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $BB/PINS_BB_VTB2.txt)
OWN=($BB/PINS_BB_VB2.txt $BB/cmds/td1_flickr_V6fK64apG0PSVB2SMK_s42.cmd $BB/check_bb.py $DEV/POST_APPLY_SHA256.txt
     $T/check_g1v15.py $T/refpin_gate.py $T/optimizer_order_check.py $T/optimizer_order_child.py $T/optimizer_order_check_20261125.json
     $G/check_g1v16.py $G/g1v16.sh $G/g1v16_manifest.py $G/G1V16_MANIFEST.json $G/replay_g1v16_real.py $G/run_g1v16_mutants.py
     $G/tests/test_g1v16.py $G/tests/test_g1v16_manifest.py $G/make_g1v16_pins.sh)   # (v2: + the manifest test)
printf '%s\n' "${BASE[@]}" "${OWN[@]}" | awk '!seen[$0]++' > $P.paths
xargs -d '\n' sha256sum < $P.paths > $P.tmp
[ "$(wc -l < $P.tmp)" = "$(wc -l < $P.paths)" ] || { echo "hash count differs"; exit 1; }
rm $P.paths; mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $G && sha256sum -c --quiet PINS_G1V16.txt ) && echo PINS_OK; sha256sum $P
