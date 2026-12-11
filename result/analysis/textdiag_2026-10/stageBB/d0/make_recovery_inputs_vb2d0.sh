#!/usr/bin/env bash
# (2026-11-27, supervision fa18c088 F2) Writes stageBB/d0/RECOVERY_INPUTS_VB2D0.txt ONCE (sha256sum format): the RECOVERY SNAPSHOT of the
# failed VB2D0 smoke's preserved files = check_vb2d0_v2.required_inputs (the smoke status + tmux log, the v1 PIN + its two smoke logs,
# every file of the smoke folder out/VB2D0_smoke and of the smoke run dir, the CPD reference args.txt). The list is built by the checker's
# own function, so the runner check, the checker's coverage check and this list name the same set. These digests are first computed now:
# they bind the files from now on and do not by themselves prove identity at smoke time (the smoke-time record is the runtime sidecar).
# Refuses to overwrite; a hashing failure leaves no list (tmp -> rename only on success). Reads only; opens no checkpoint with torch.
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0; L=$D/RECOVERY_INPUTS_VB2D0.txt
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
[ ! -e $L ] || { echo "$L exists"; exit 1; }
env -u PYTHONPATH CUDA_VISIBLE_DEVICES= $PY -I -c "
import sys; sys.path.insert(0, '$D')
import check_vb2d0_v2 as V
d, r = V.CB.rdir(V.TAG), V.CB.rdir(V.REFTAG)
assert d and r, 'run dirs not unique'
print('\n'.join(V.required_inputs(V.P, d, r)))" > $L.paths
xargs -d '\n' sha256sum < $L.paths > $L.tmp
[ "$(wc -l < $L.tmp)" = "$(wc -l < $L.paths)" ] || { echo "hash count differs"; exit 1; }
rm $L.paths; mv $L.tmp $L
echo "$L: $(wc -l < $L) entries"; sha256sum -c --quiet $L && echo INPUTS_OK; sha256sum $L
