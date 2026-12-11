#!/usr/bin/env bash
# (2026-12-03, RO score package verification) real one-cell base reproduction smoke: CURB nus e009 s42 re-extracted on the CURRENT
# applied tree with the runner's exact extraction + compat command lines (CPU, 8 threads, same env) into a SCRATCH dir; then the stored
# T2CT code is compared array by array (bitwise) and the new legacy mAP@R with the stored compat value (1e-9). Reads base values only.
# Usage: smoke_base_repro.sh <scratch_out_dir> <record.json>
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; S=$TD/stageSR; R=$TD/stageRO/score
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
SO=$1; REC=$2
EPD=/home/yschoi/GroundedDNA/result/261129+nuswide_setting1_td1_nus_V6fK64apG0PSCURB_N59_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009
STORED=$TD/stageT2CT/score/out/codes/nus/e009/CURB_nus_s42
export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cd "$TD" || exit 2
[ ! -e "$SO" ] && [ ! -e "$REC" ] || { echo "outputs exist"; exit 4; }
mkdir -p "$SO" || exit 2
EXP=$("$PY" -I -c 'import json,sys; print(repr(json.load(open(sys.argv[1]))["compat"]["legacy_mAP_at_R"]))' "${STORED}_compat.json") || exit 2
t0=$(date +%s); echo "START $(date '+%F %T %Z')"
timeout --kill-after=60 7200 env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 \
  "$PY" stageRA/postbio_score.py --mode BIOG -- "$S/sr_codes.py" --result_dir "$EPD" --out "$SO/CURB_nus_s42.npz" > "$SO/CURB_nus_s42.log" 2>&1
rc=$?; t1=$(date +%s); echo "extraction rc=$rc seconds=$((t1-t0))"; [ $rc -eq 0 ] || exit 10
env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 timeout 1800 "$PY" "$S/sr_score.py" --dataset nus --codes "CURB_s42=$SO/CURB_nus_s42.npz" --compat \
  --expect "$EXP" --out "$SO/CURB_nus_s42_compat.json" >> "$SO/CURB_nus_s42.log" 2>&1
rc=$?; t2=$(date +%s); echo "compat rc=$rc seconds=$((t2-t1))"
"$PY" -I - "$SO/CURB_nus_s42.npz" "${STORED}.npz" "$SO/CURB_nus_s42.json" "$SO/CURB_nus_s42_compat.json" "${STORED}_compat.json" "$REC" "$rc" "$((t1-t0))" "$((t2-t1))" <<'PYEOF'
import json, sys
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score")
import ro_check as C
new, old, side, comp, old_comp, rec, crc, te, tc = sys.argv[1:10]
ok, why = C.arrays_equal(C.npz_arrays(new), C.npz_arrays(old))
s, c, oc = json.load(open(side)), json.load(open(comp)), json.load(open(old_comp))
leg_new, leg_cmp, leg_old = s["legacy_mAP_at_R"], c["compat"]["legacy_mAP_at_R"], oc["compat"]["legacy_mAP_at_R"]
r = {"entry": "CURB_nus_s42_e009 (base reproduction control smoke)", "new_npz": [new, C.sha(new)], "stored_npz": [old, C.sha(old)],
     "arrays_equal": ok, "detail": why, "npz_bytes_equal": C.sha(new) == C.sha(old),
     "legacy_new_vs_stored_compat_abs_diff": abs(leg_new - leg_old), "compat_new_vs_stored_compat_abs_diff": abs(leg_cmp - leg_old),
     "legacy_gate_1e-9": abs(leg_new - leg_old) <= 1e-9 and abs(leg_cmp - leg_old) <= 1e-9, "compat_rc": int(crc),
     "device": s.get("device"), "wrapper_mode": (s.get("wrapper") or {}).get("mode"), "n_imported_sources": len(s.get("imported_sources") or {}),
     "extraction_seconds": int(te), "compat_seconds": int(tc)}
r["pass"] = bool(ok and r["legacy_gate_1e-9"] and int(crc) == 0)
json.dump(r, open(rec, "x"), indent=1)
print(json.dumps({k: r[k] for k in ("arrays_equal", "npz_bytes_equal", "legacy_gate_1e-9", "compat_rc", "extraction_seconds", "pass")}))
sys.exit(0 if r["pass"] else 1)
PYEOF
rc=$?; echo "END $(date '+%F %T %Z') rc=$rc"; exit $rc
