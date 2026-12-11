#!/usr/bin/env bash
# (2026-12-03) negative control of ro_wiring_check.py (load only): a manifest copy whose CURBRO nus e009 entry points to the CURBTSOT
# checkpoint and whose CURBTSOT nus e009 entry points to the CURBRO checkpoint (args unchanged) must give ok=false for both and PASS=False.
# Usage: wiring_negative_control.sh <scratch_dir>
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; R=$TD/stageRO/score; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
SD=$1; mkdir -p "$SD" || exit 2
"$PY" -I - "$R/ro_manifest.json" "$SD/neg_manifest.json" <<'PYEOF' || exit 2
import json, sys
m = json.load(open(sys.argv[1]))
E = {e["name"]: e for e in m["entries"]}
ro, ts = E["CURBRO_nus_s42_e009"], E["CURBTSOT_nus_s42_e009"]
ro["checkpoint"], ts["checkpoint"] = ts["checkpoint"], ro["checkpoint"]
m["entries"] = [E["CURB_nus_s42_e009"], ro, ts]
json.dump(m, open(sys.argv[2], "x"), indent=1)
PYEOF
timeout --kill-after=60 900 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 "$PY" -I "$R/verification/ro_wiring_check.py" "$SD/neg_manifest.json" "$SD/neg_out.json"
rc=$?; echo "checker rc=$rc (expected 1)"
"$PY" -I -c 'import json,sys; j=json.load(open(sys.argv[1])); print({k: (v["ok"], v.get("error","")[:90]) for k,v in j["entries"].items()}, "PASS=", j["pass"])' "$SD/neg_out.json"
[ "$rc" -eq 1 ] && exit 0 || exit 1
