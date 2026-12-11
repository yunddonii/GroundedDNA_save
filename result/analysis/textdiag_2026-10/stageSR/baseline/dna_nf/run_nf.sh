#!/usr/bin/env bash
# NF one-shot runner (CPU only, no training): FIRST the fail-closed COCO control (re-extract CIBHash E* and final with the
# NF extractor -> bitwise equal to extract14; re-score them with CURRENT / CPD / TC -> equal to SRB_DNA_s42.json and
# SRB_s42.json), and only then NUS / Flickr extraction (manifest listed rows) -> NF scoring per dataset (gates G1-G9) ->
# table. Stops at the first failure and exits with that step's status (control failures exit 4); no retry, no override.
# Refusals before any work: placeholder manifest sha (2), existing output (2), manifest sha (2), free disk < 2 GiB (2),
# PIN (3). Outputs are never deleted and an output directory is never reused. Limits: 8 threads, 32 GiB virtual memory,
# per-step timeouts, output cap 512 MiB (exit 17 after the run, 18 if the size cannot be measured; nothing is removed).
# Production runs go through run_nf_prod.sh (NF-L1): it refuses the test knobs below and runs this file under env -i.
# NF_DRY=1 prints the commands instead of running the python steps; NF_DRY_FAIL=<step> makes that dry step return 4 (tests).
set -u
HERE=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
MAN=$HERE/manifest/NF_MANIFEST_s42.json
MAN_SHA=9203455b056c640d4d10894ad92099a1e2aee0562c56ba45c158c6cc3df7433a
PINS=${NF_PINS:-$HERE/PINS_NF.txt}
OUT=${1:-$HERE/out_20261129}
DRY=${NF_DRY:-0}
DRY_FAIL=${NF_DRY_FAIL:-}
CAP_BYTES=536870912
MIN_FREE=2147483648
# test-only knobs that can only TIGHTEN the limits (smaller cap / larger free-disk minimum)
if [ -n "${NF_TEST_CAP_BYTES:-}" ] && [ "$NF_TEST_CAP_BYTES" -lt "$CAP_BYTES" ]; then CAP_BYTES=$NF_TEST_CAP_BYTES; fi
if [ -n "${NF_TEST_MIN_FREE:-}" ] && [ "$NF_TEST_MIN_FREE" -gt "$MIN_FREE" ]; then MIN_FREE=$NF_TEST_MIN_FREE; fi
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

if [ "$MAN_SHA" = "@MAN_SHA@" ]; then echo "[nf] refuse: manifest sha placeholder not filled"; exit 2; fi
if [ -e "$OUT" ]; then echo "[nf] refuse: output $OUT exists"; exit 2; fi
if ! echo "$MAN_SHA  $MAN" | sha256sum -c --quiet - ; then echo "[nf] refuse: manifest sha mismatch"; exit 2; fi
FREE=$(df -B1 --output=avail "$(dirname "$OUT")" | tail -1 | tr -d ' ')
if [ -z "$FREE" ] || [ "$FREE" -lt "$MIN_FREE" ]; then echo "[nf] refuse: free disk ${FREE:-unknown} B < $MIN_FREE B"; exit 2; fi
if ! sha256sum -c --quiet "$PINS"; then echo "[nf] refuse: PIN verify failed before the run"; exit 3; fi
ulimit -v 33554432 || { echo "[nf] refuse: cannot set the memory limit"; exit 2; }
echo "[nf] start $(date '+%Y-%m-%d %H:%M:%S %Z') pins_pre=ok out=$OUT dry=$DRY"

mkdir -p "$OUT/extract/coco" "$OUT/extract/nus" "$OUT/extract/flickr" "$OUT/score" "$OUT/logs"
step() {
  local name=$1 tmo=$2; shift 2
  echo "[nf] $(date '+%H:%M:%S') $name"
  if [ "$DRY" = 1 ]; then echo "DRY: $*"; if [ "$name" = "$DRY_FAIL" ]; then echo "[nf] $name rc=4"; return 4; fi; return 0; fi
  timeout -k 60 "$tmo" "$@" > "$OUT/logs/$name.log" 2>&1
  local rc=$?
  echo "[nf] $name rc=$rc"
  return $rc
}

# ---- fail-closed COCO control: nothing for NUS / Flickr starts unless all three control steps pass
for role in estar final; do
  step "control_ext_coco_cibhash_$role" 900 "$PY" -I "$HERE/nf_extract.py" --manifest "$MAN" --manifest_sha256 "$MAN_SHA" \
    --dataset coco --method cibhash --role "$role" --out "$OUT/extract/coco/cibhash_${role}.npz" || exit $?
done
step control_score_coco 3600 "$PY" -I "$HERE/nf_score.py" --dataset coco --manifest "$MAN" --manifest_sha256 "$MAN_SHA" \
  --extract_dir "$OUT/extract" --out "$OUT/score/NF_CONTROL_coco.json" || exit $?
echo "[nf] control passed"

for ds in nus flickr; do
  rows=$("$PY" -I -c "import json,sys
m=json.load(open(sys.argv[1]))['datasets'][sys.argv[2]]['methods']
for k,v in m.items():
    for r in ('estar','final'):
        if v[r].get('status')=='listed': print(k, r)" "$MAN" "$ds") || exit 6
  while read -r meth role; do
    step "ext_${ds}_${meth}_${role}" 900 "$PY" -I "$HERE/nf_extract.py" --manifest "$MAN" --manifest_sha256 "$MAN_SHA" \
      --dataset "$ds" --method "$meth" --role "$role" --out "$OUT/extract/$ds/${meth}_${role}.npz" || exit $?
  done <<< "$rows"
done

for ds in nus flickr; do
  step "score_$ds" 3600 "$PY" -I "$HERE/nf_score.py" --dataset "$ds" --manifest "$MAN" --manifest_sha256 "$MAN_SHA" \
    --extract_dir "$OUT/extract" --out "$OUT/score/NF_DNA_${ds}_s42.json" || exit $?
done
step table 300 "$PY" -I "$HERE/nf_table.py" --score_dir "$OUT/score" --out "$OUT/NF_DNA_TABLE.md" || exit $?

if ! sha256sum -c --quiet "$PINS"; then echo "[nf] PIN verify failed after the run"; exit 3; fi
echo "[nf] pins_post=ok"
# (NF-L2, 2026-11-29) du rc and value are checked; measurement failure exits 18, cap exceeded 17; outputs are kept
bash "$HERE/nf_size_check.sh" "$OUT" "$CAP_BYTES"
SRC=$?
if [ "$SRC" -ne 0 ]; then echo "[nf] final rc=$SRC (size check)"; exit "$SRC"; fi
echo "[nf] ok $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "[nf] final rc=0"
exit 0
