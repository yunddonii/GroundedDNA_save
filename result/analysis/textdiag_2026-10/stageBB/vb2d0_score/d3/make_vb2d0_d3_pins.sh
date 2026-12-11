#!/usr/bin/env bash
# Writes stageBB/vb2d0_score/d3/PINS_VB2D0_D3.txt ONCE: every entry of stageSR/diag3/d3/PINS_D3.txt (the accepted D3 tool, identity module
# and snapshot files; verified unchanged first) + the stored accepted D3 result + the manifest + every row's checkpoint / runtime / args
# (the 9 endpoint rows only; each checkpoint re-hashed from its bytes and required to equal its record) + this stage's files.
# (revised after supervision 9947109a D2; draft in ../draft0_preserved/) The row producer runs as its own command into a file and its exit
# status is checked BEFORE the rows are used: any failed assertion (in any row, first or last) leaves no PIN and no temporary file; the
# row list must be exactly 27 paths (9 rows x checkpoint / runtime / args). Refuses to overwrite; tmp -> rename only on success.
# VB2D0_D3_DIR / D3_SRC_DIR override the two directories (synthetic tests only).
set -euo pipefail
D=${VB2D0_D3_DIR:-/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/d3}; P=$D/PINS_VB2D0_D3.txt
S=${D3_SRC_DIR:-/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/d3}
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
[ ! -e $P ] || { echo "$P exists"; exit 1; }
[ -f $D/vb2d0_d3_manifest.json ] || { echo "no manifest"; exit 1; }
( cd $S && sha256sum -c --quiet PINS_D3.txt ) || { echo "a PINS_D3 entry changed; refusing"; exit 1; }
mapfile -t BASE < <(awk '{print $2}' $S/PINS_D3.txt)
RF=$P.rows
if ! $PY -I - "$D/vb2d0_d3_manifest.json" > $RF <<'PYEOF'
import hashlib, json, sys
m = json.load(open(sys.argv[1]))
for r in m["rows"]:
    h = hashlib.sha256(open(r["ckpt_path"], "rb").read()).hexdigest()
    assert h == r["ckpt_sha256_record"], r["ckpt_path"]
    for k in ("ckpt_path", "runtime_path", "args_path"):
        print(r[k])
PYEOF
then
  rm -f $RF; echo "row producer failed: no PIN written"; exit 1
fi
mapfile -t ROWS < $RF; rm -f $RF
[ "${#ROWS[@]}" -eq 27 ] || { echo "row list has ${#ROWS[@]} paths, expected 27: no PIN written"; exit 1; }
OWN=($S/PINS_D3.txt $S/out_d3_s42/D3_shift.json $D/vb2d0_d3_manifest.json $D/vb2d0_d3.py $D/vb2d0_d3_manifest.py $D/run_vb2d0_d3.sh
     $D/make_vb2d0_d3_pins.sh $D/tests/test_vb2d0_d3.py $D/tests/test_make_d3_pins.sh)
printf '%s\n' "${BASE[@]}" "${ROWS[@]}" "${OWN[@]}" | awk '!seen[$0]++' > $P.paths
xargs -d '\n' sha256sum < $P.paths > $P.tmp
[ "$(wc -l < $P.tmp)" = "$(wc -l < $P.paths)" ] || { rm -f $P.tmp $P.paths; echo "hash count differs"; exit 1; }
rm $P.paths; mv $P.tmp $P
echo "$P: $(wc -l < $P) entries"; ( cd $D && sha256sum -c --quiet PINS_VB2D0_D3.txt ) && echo PINS_OK; sha256sum $P
