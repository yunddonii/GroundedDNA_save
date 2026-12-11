#!/usr/bin/env bash
# Writes stageBB/vb2d0_score/d3/PINS_VB2D0_D3.txt ONCE: every entry of stageSR/diag3/d3/PINS_D3.txt (the accepted D3 tool, identity module
# and snapshot files; verified unchanged first) + the stored accepted D3 result + the manifest + every row's checkpoint / runtime / args
# (from the manifest, re-hashed now; a checkpoint must equal its record) + this stage's files. Refuses to overwrite; tmp -> rename.
set -euo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/d3; P=$D/PINS_VB2D0_D3.txt
S=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/d3
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ -f $D/vb2d0_d3_manifest.json ] || { echo "no manifest"; exit 1; }
( cd $S && sha256sum -c --quiet PINS_D3.txt ) || { echo "a PINS_D3 entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $S/PINS_D3.txt)
mapfile -t ROWS < <(/home/yschoi/.conda/envs/dna_hashing/bin/python -I -c "
import json, hashlib, sys
m = json.load(open('$D/vb2d0_d3_manifest.json'))
for r in m['rows']:
    h = hashlib.sha256(open(r['ckpt_path'], 'rb').read()).hexdigest()
    assert h == r['ckpt_sha256_record'], r['ckpt_path']
    for k in ('ckpt_path', 'runtime_path', 'args_path'):
        print(r[k])")
OWN=($S/PINS_D3.txt $S/out_d3_s42/D3_shift.json $D/vb2d0_d3_manifest.json $D/vb2d0_d3.py $D/vb2d0_d3_manifest.py $D/run_vb2d0_d3.sh
     $D/make_vb2d0_d3_pins.sh $D/tests/test_vb2d0_d3.py)
printf '%s\n' "${BASE[@]}" "${ROWS[@]}" "${OWN[@]}" | awk '!seen[$0]++' > $P.paths
xargs -d '\n' sha256sum < $P.paths > $P.tmp
[ "$(wc -l < $P.tmp)" = "$(wc -l < $P.paths)" ] || { echo "hash count differs"; exit 1; }
rm $P.paths; mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $D && sha256sum -c --quiet PINS_VB2D0_D3.txt ) && echo PINS_OK; sha256sum $P
