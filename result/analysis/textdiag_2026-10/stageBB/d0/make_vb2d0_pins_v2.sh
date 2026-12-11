#!/usr/bin/env bash
# (2026-11-27, supervision fa18c088) Writes stageBB/d0/PINS_BB_VB2D0_v2.txt ONCE (sha256sum format). Contents:
#   every entry of PINS_BB_VB2D0.txt (209; the v1 PIN must still be a62b73ac and verify, so nothing the smoke ran on has changed),
#   + PINS_BB_VB2D0.txt itself, + the frozen RECOVERY_INPUTS_VB2D0.txt list,
#   + the v2 files: check_vb2d0_v2.py, run_vb2d0_v2.sh, this script, make_recovery_inputs_vb2d0.sh, run_vb2d0_v2_mutants.py,
#     tests/test_vb2d0_v2.py, tests/fake_runner_check_v2.sh.
# Refuses to overwrite; a hashing failure or a changed v1 entry leaves no PINS file (tmp -> rename only on success).
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0; P=$D/PINS_BB_VB2D0_v2.txt; V1=$D/PINS_BB_VB2D0.txt
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ "$(sha256sum $V1 | cut -d' ' -f1)" = a62b73aca20400c859ad38c28971c1529ca4c409e17efac4bee0200dee1a623d ] || { echo "v1 PIN is not a62b73ac"; exit 1; }
( cd $D && sha256sum -c --quiet PINS_BB_VB2D0.txt ) || { echo "a v1 PIN entry changed; refusing"; exit 1; }
[ -f $D/RECOVERY_INPUTS_VB2D0.txt ] || { echo "no recovery inputs list"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $V1)
OWN=($V1 $D/RECOVERY_INPUTS_VB2D0.txt $D/check_vb2d0_v2.py $D/run_vb2d0_v2.sh $D/make_vb2d0_pins_v2.sh $D/make_recovery_inputs_vb2d0.sh
     $D/run_vb2d0_v2_mutants.py $D/tests/test_vb2d0_v2.py $D/tests/fake_runner_check_v2.sh)
printf '%s\n' "${BASE[@]}" "${OWN[@]}" | awk '!seen[$0]++' | xargs sha256sum > $P.tmp
[ "$(wc -l < $P.tmp)" = "$(( ${#BASE[@]} + ${#OWN[@]} ))" ] || { echo "entry count differs"; exit 1; }
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $D && sha256sum -c --quiet PINS_BB_VB2D0_v2.txt ) && echo PINS_OK; sha256sum $P
