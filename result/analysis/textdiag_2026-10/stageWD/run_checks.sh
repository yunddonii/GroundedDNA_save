#!/usr/bin/env bash
# usage: run_checks.sh <observe|final>  -- lambda_W = 0 control + mutants M1-M3 on CPD Flickr e004 (CPU).
# observe: run and keep the outputs; final: also require rc != 0 and the declared marker (mutant_markers.json) for every mutant,
# rc 0 for the control. The real wdiag.py is never edited; mutants are copies written by make_mutants.py.
set -uo pipefail
MODE="$1"; D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
CK="/home/yschoi/GroundedDNA/result/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e004"
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
O=$D/checks/$MODE; mkdir -p "$O"; cd "$D"
"$PY" make_mutants.py > "$O/mutant_sha.txt"
sha256sum wdiag.py mutants/*/wdiag.py > "$O/sources.sha256"
run() { local name="$1"; shift; timeout --kill-after=30 1200 "$PY" "$@" > "$O/$name.log" 2>&1; echo "$name rc=$?" | tee -a "$O/rc.txt"; }
: > "$O/rc.txt"
run C0_lambda0 wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --lambda_w_override 0 --out "$O/C0_lambda0.json"
run M1_W_detached mutants/M1_W_detached/wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --out "$O/M1.json"
run M2_val_row mutants/M2_val_row/wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --out "$O/M2.json"
run M3_plain_view1 mutants/M3_plain_view1/wdiag.py fidelity --record records/cpd_flickr_e004.pt --ckpt_dir "$CK" --epoch 4 --out "$O/M3.json"
if [ "$MODE" = final ]; then
  "$PY" - "$O" <<'PYEOF'
import json, re, sys
O = sys.argv[1]; mk = json.load(open(f"{O}/../../mutant_markers.json"))
rc = dict(l.strip().split(" rc=") for l in open(f"{O}/rc.txt") if l.strip())
ok = rc.get("C0_lambda0") == "0"
print("C0_lambda0 rc", rc.get("C0_lambda0"), "PASS" if ok else "FAIL")
for name, marker in mk.items():
    txt = open(f"{O}/{name}.log").read()
    hit = rc.get(name) not in (None, "0") and marker in txt
    print(name, "rc", rc.get(name), "marker found" if marker in txt else "marker MISSING", "DETECTED" if hit else "NOT DETECTED")
    ok &= hit
print("FINAL", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
fi
