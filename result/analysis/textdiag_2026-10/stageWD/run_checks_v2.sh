#!/usr/bin/env bash
# usage: run_checks_v2.sh <observe|final>  -- (2026-11-25 follow-up) controls on the real wdiag.py + mutant battery M1-M7 (copies in
# mutants_v2/). Every entry is a check that must exit 0 on the real code; under its mutant the same check must exit nonzero.
# final: also require each mutant's declared marker (mutant_markers_v2.json). CPU only; nothing outside stageWD is written.
set -uo pipefail
MODE="$1"; D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
CK="/home/yschoi/GroundedDNA/result/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e004"
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
O=$D/checks/v2_$MODE; [ -e "$O" ] && { echo "REFUSED: $O exists"; exit 2; }; mkdir -p "$O"; cd "$D"
"$PY" make_mutants_v2.py > "$O/mutant_sha.txt"
sha256sum wdiag.py tests_wd.py mutants_v2/*/wdiag.py records/fixture_argsdiff_flickr_e004.pt > "$O/sources.sha256"
: > "$O/rc.txt"
run() { local name="$1"; shift; timeout --kill-after=30 1500 "$@" > "$O/$name.log" 2>&1; echo "$name rc=$?" >> "$O/rc.txt"; tail -1 "$O/rc.txt"; }
# args-diff integration check: exit 0 iff fidelity on the fixture record reports pass false with lambda_wasserstein in args_diffs
argsdiff() { local wd="$1" out="$2"
  "$PY" "$wd" fidelity --record records/fixture_argsdiff_flickr_e004.pt --ckpt_dir "$CK" --epoch 4 --out "$out"; echo "fidelity rc=$?"
  "$PY" - "$out" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
ok = r["pass"] is False and "lambda_wasserstein" in r["args_diffs"]
print("ARGSDIFF CAUGHT" if ok else f"ARGSDIFF NOT CAUGHT (pass {r['pass']}, args_diffs {list(r['args_diffs'])})")
sys.exit(0 if ok else 1)
PYEOF
}
# overwrite refusal: measure must refuse an existing --out and leave it byte-identical
overwrite() { local wd="$1" f="$O/existing_output.json"
  printf '{"sentinel": "do not overwrite"}\n' > "$f"; local h0; h0=$(sha256sum "$f" | cut -c1-64)
  "$PY" "$wd" measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --out "$f"; local rc=$?
  local h1; h1=$(sha256sum "$f" | cut -c1-64); echo "measure rc=$rc same_bytes=$([ "$h0" = "$h1" ] && echo yes || echo no)"
  [ "$rc" -ne 0 ] && [ "$h0" = "$h1" ]
}
export -f argsdiff overwrite; export PY CK O
run C0_lambda0 "$PY" wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --lambda_w_override 0 --out "$O/C0_lambda0.json"
run C1_overwrite_refused bash -c 'overwrite wdiag.py'
run C2_fixtures "$PY" tests_wd.py --wdiag wdiag.py --out "$O/C2_fixtures.json"
run C3_argsdiff bash -c "argsdiff wdiag.py $O/C3_argsdiff.json"
run M1_W_detached "$PY" mutants_v2/M1_W_detached/wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --out "$O/M1.json"
run M2_val_row "$PY" mutants_v2/M2_val_row/wdiag.py measure --ckpt_dir "$CK" --epoch 4 --batches batches/flickr25k.json --batch_ids 0 --out "$O/M2.json"
run M3_plain_view1 "$PY" mutants_v2/M3_plain_view1/wdiag.py fidelity --record records/cpd_flickr_e004.pt --ckpt_dir "$CK" --epoch 4 --out "$O/M3.json"
run M4_finite_checks_removed "$PY" tests_wd.py --wdiag mutants_v2/M4_finite_checks_removed/wdiag.py --out "$O/M4.json"
run M5_allow_nan_true "$PY" tests_wd.py --wdiag mutants_v2/M5_allow_nan_true/wdiag.py --out "$O/M5.json"
run M6_args_diffs_ignored bash -c "argsdiff mutants_v2/M6_args_diffs_ignored/wdiag.py $O/M6.json"
run M6b_args_diffs_ignored_unit "$PY" tests_wd.py --wdiag mutants_v2/M6_args_diffs_ignored/wdiag.py --out "$O/M6b.json"
run M7_rows_in_opt_ignored "$PY" tests_wd.py --wdiag mutants_v2/M7_rows_in_opt_ignored/wdiag.py --out "$O/M7.json"
if [ "$MODE" = final ]; then
  "$PY" - "$O" <<'PYEOF'
import json, sys
O = sys.argv[1]; mk = json.load(open(f"{O}/../../mutant_markers_v2.json"))
rc = dict(l.strip().split(" rc=") for l in open(f"{O}/rc.txt") if l.strip())
ok = True
for c in ("C0_lambda0", "C1_overwrite_refused", "C2_fixtures", "C3_argsdiff"):
    print(c, "rc", rc.get(c), "PASS" if rc.get(c) == "0" else "FAIL"); ok &= rc.get(c) == "0"
for name, marker in mk.items():
    txt = open(f"{O}/{name}.log").read()
    hit = rc.get(name) not in (None, "0") and marker in txt
    print(name, "rc", rc.get(name), "marker found" if marker in txt else "marker MISSING", "DETECTED" if hit else "NOT DETECTED")
    ok &= hit
print("FINAL", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PYEOF
fi
