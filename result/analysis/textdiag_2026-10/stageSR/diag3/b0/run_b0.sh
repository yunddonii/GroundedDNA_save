#!/usr/bin/env bash
# B0 runner v2 (PREPARED; runs only after supervision clearance of this exact package). One invocation = the one attempt.
# CPU only (CUDA hidden), no training, no write to any input. The model's text modules run on cached caption features of
# CURRENT s42 COCO (validation queries 1,000 + opt_train gallery 9,000); one train-mode forward of a deep copy on 64 gallery
# rows is the real-path equivalence check. Stops at the first refusal; no retry, no overwrite, no relaxed condition.
# Limits: 8 CPU threads, ulimit -v 48 GiB, timeout 2400 s (+60 s kill-after), output cap 20 MiB.
# Preflight: PINS_B0.txt all match; output directory absent. Post-run: pins re-verified (rc 12 if changed); output cap;
# the imported module files recorded by the run are compared with the pins (reported, not a gate).
# Usage: run_b0.sh
set -u
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/b0
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
PINS=$D/PINS_B0.txt
OUT=$D/out_b0_s42
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5   # v2 A (the tool also forces it)
cd $D || exit 90
sha256sum -c --quiet $PINS || { echo "[b0] pins broken"; exit 3; }
[ ! -e $OUT ] || { echo "[b0] $OUT exists; B0 runs once"; exit 4; }
mkdir -p $OUT || exit 5
ulimit -v 50331648 || exit 6
T0=$(date +%s); echo "[b0] preflight ok; start $(date '+%F %T %Z')"
timeout --kill-after=60 2400 env -u PYTHONPATH -u SR_SRC $PY -I $D/b0_target.py --out $OUT/B0_CURRENT_s42.json --threads 8 \
  > $OUT/b0_target.log 2>&1
RC=$?
echo "[b0] b0_target rc=$RC $(( $(date +%s) - T0 ))s end $(date '+%F %T %Z')"
sha256sum -c --quiet $PINS; PRC=$?
echo "[b0] post-run pins rc=$PRC"
USED=$(du -sb $OUT | cut -f1); echo "[b0] output bytes $USED"
[ "$USED" -le 20971520 ] || { echo "[b0] output cap exceeded"; exit 11; }
if [ $RC -eq 0 ]; then
  env -u PYTHONPATH $PY -I - "$OUT/B0_CURRENT_s42.json" "$PINS" <<'PY'
import json, sys
res = json.load(open(sys.argv[1])); pins = {}
for line in open(sys.argv[2]):
    h, p = line.split(None, 1); pins[p.strip()] = h
imp = dict(res.get("imported_tree_sources", {}))
cb = res.get("configuration_binding", {})                       # v2 B: the dynamically executed helper and config.pt
if cb.get("sign_helper"):
    imp[cb["sign_helper"]["path"]] = cb["sign_helper"]["sha256"]
if cb.get("config_path"):
    imp[cb["config_path"]] = cb.get("config_sha256")
unpinned = sorted(p for p in imp if p not in pins)
changed = sorted(p for p in imp if p in pins and pins[p] != imp[p])
print(f"[b0] imported tree files {len(imp)}; unpinned {len(unpinned)}; hash differs from pin {len(changed)}")
for p in unpinned + changed:
    print("[b0]   ", p)
PY
fi
[ $PRC -eq 0 ] || exit 12
exit $RC
