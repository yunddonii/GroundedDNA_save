#!/usr/bin/env bash
# (2026-11-27 17:4x, supervision review of 0f02e20a) Writes stageBB/d0/PINS_BB_VB2D0_v3.txt ONCE (sha256sum format): every entry of
# PINS_BB_VB2D0_v2.txt (218; must still be 6bac0a43 and verify) + PINS_BB_VB2D0_v2.txt itself + the v3 files (check_vb2d0_v3.py,
# run_vb2d0_v3.sh, this script, run_vb2d0_v3_mutants.py, tests/test_vb2d0_v3.py, tests/fake_runner_check_v3.sh) + the scoring pre-note.
# RECOVERY_INPUTS_VB2D0.txt (2eaf49e9) is unchanged and already in v2. Refuses to overwrite; tmp -> rename only on success.
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0; P=$D/PINS_BB_VB2D0_v3.txt; V2=$D/PINS_BB_VB2D0_v2.txt
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ "$(sha256sum $V2 | cut -d' ' -f1)" = 6bac0a43c8904803054baa3a7ee1f65e48f6a94dee9fbc289992778b4a398b6b ] || { echo "v2 PIN is not 6bac0a43"; exit 1; }
( cd $D && sha256sum -c --quiet PINS_BB_VB2D0_v2.txt ) || { echo "a v2 PIN entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $V2)
OWN=($V2 $D/check_vb2d0_v3.py $D/run_vb2d0_v3.sh $D/make_vb2d0_pins_v3.sh $D/run_vb2d0_v3_mutants.py $D/tests/test_vb2d0_v3.py
     $D/tests/fake_runner_check_v3.sh $D/VB2D0_SCORING_PRENOTE_20261127.md)
printf '%s\n' "${BASE[@]}" "${OWN[@]}" | awk '!seen[$0]++' | xargs sha256sum > $P.tmp
[ "$(wc -l < $P.tmp)" = "$(( ${#BASE[@]} + ${#OWN[@]} ))" ] || { echo "entry count differs"; exit 1; }
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $D && sha256sum -c --quiet PINS_BB_VB2D0_v3.txt ) && echo PINS_OK; sha256sum $P
