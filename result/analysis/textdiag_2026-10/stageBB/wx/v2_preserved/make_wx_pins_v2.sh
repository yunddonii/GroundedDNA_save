#!/usr/bin/env bash
# Writes stageBB/wx/PINS_WX.txt once: every entry of stageBB/PINS_BB_VTB2.txt (193, the traced trainer / model / loss / dataloader / CLIP
# snapshot set of the VTB2 training on this tree; verified unchanged first) + stageWD/wdiag.py (the trainer-input helpers reused as in
# E-T2) + this stage's files (incl. wx_manifest.json, whose entries carry the checkpoint / cache / whitening byte identities).
# Refuses to overwrite; any failure leaves no PINS file.
set -euo pipefail
BB=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB; X=$BB/wx; P=$X/PINS_WX.txt
[ ! -e $P ] || { echo "$P exists"; exit 1; }
( cd $BB && sha256sum -c --quiet PINS_BB_VTB2.txt ) || { echo "a PINS_BB_VTB2 entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $BB/PINS_BB_VTB2.txt)
OWN=(/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/wdiag.py $X/wx_diag.py $X/wx_manifest.py $X/wx_manifest.json
     $X/run_wx.sh $X/make_wx_pins.sh $X/run_wx_mutants.py $X/tests/test_wx.py $X/tests/fake_runner_check.sh)
printf '%s\n' "${BASE[@]}" "${OWN[@]}" | awk '!seen[$0]++' | xargs sha256sum > $P.tmp
mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $X && sha256sum -c --quiet PINS_WX.txt ) && echo PINS_OK; sha256sum $P
