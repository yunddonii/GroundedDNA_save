#!/usr/bin/env bash
# Writes stageBB/d0/PINS_BB_VB2D0.txt once (sha256sum format). Contents:
#   every entry of stageBB/PINS_BB_VTB2.txt (193: the traced trainer / entry / compact_save / scorer / cache set of the last training on
#   this tree, incl. the supervisor-added lazy imports), re-hashed now and required to be unchanged;
#   + stageBB/PINS_BB_VB2.txt, stageBB/check_bb.py and the four VB2 commands gen_vb2d0.py reads;
#   + this stage's own files and the four VB2D0 commands.
# Refuses to overwrite; a hashing failure or any changed VTB2-pinned file leaves no PINS file (tmp -> rename only on success).
set -euo pipefail
BB=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB; D=$BB/d0; P=$D/PINS_BB_VB2D0.txt
[ ! -e $P ] || { echo "$P exists"; exit 1; }
( cd $BB && sha256sum -c --quiet PINS_BB_VTB2.txt ) || { echo "a PINS_BB_VTB2 entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $BB/PINS_BB_VTB2.txt)
EXTRA=($BB/PINS_BB_VB2.txt $BB/check_bb.py $BB/cmds/td1_coco_V6c1fK64apG0PSLT10W15VB2_N44_s42.cmd $BB/cmds/td1_nus_V6fK64apG0PSVB2_N9_s42.cmd
       $BB/cmds/td1_flickr_V6fK64apG0PSVB2_N9_s42.cmd $BB/cmds/td1_flickr_V6fK64apG0PSVB2SMK_s42.cmd)
OWN=($D/gen_vb2d0.py $D/check_vb2d0.py $D/run_vb2d0.sh $D/make_vb2d0_pins.sh $D/run_vb2d0_mutants.py $D/tests/test_vb2d0.py
     $D/tests/fake_runner_check.sh $D/cmds/*.cmd)
printf '%s\n' "${BASE[@]}" "${EXTRA[@]}" "${OWN[@]}" | awk '!seen[$0]++' | xargs sha256sum > $P.tmp
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $D && sha256sum -c --quiet PINS_BB_VB2D0.txt ) && echo PINS_OK; sha256sum $P
