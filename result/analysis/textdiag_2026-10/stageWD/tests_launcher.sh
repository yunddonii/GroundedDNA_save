#!/usr/bin/env bash
# usage: tests_launcher.sh   -- (2026-11-25 follow-up W2) launcher tests. Only L1 uses the real PINS_WD.json, and only with --dry_run.
# Every test that may execute uses a FAKE manifest of corrupt checkpoints (so a broken guard could never start the real 112 runs).
set -uo pipefail
D=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
T=$D/launcher_tests/run_$(date +%Y%m%d_%H%M%S); mkdir -p "$T"; cd "$D"
REAL="/home/yschoi/GroundedDNA/result/261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt"
for e in 004 009; do
  F=$T/fake_run_e$e/epoch_ckpt/e$e; mkdir -p "$F"; cp "$REAL/e$e/args.txt" "$REAL/e$e/model_state_dict.pth.runtime.json" "$F/"
  head -c 4096 /dev/urandom > "$F/model_state_dict.pth"
done
"$PY" - "$T" <<'PYEOF'
import hashlib, json, sys
T = sys.argv[1]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
items = []
for e in (4, 9):
    d = f"{T}/fake_run_e{e:03d}/epoch_ckpt/e{e:03d}"
    items.append({"arm": "CPD", "dataset": "flickr25k", "epoch": e, "ckpt_dir": d, "status": "present",
                  "model_sha256": sha(f"{d}/model_state_dict.pth"), "args_sha256": sha(f"{d}/args.txt")})
json.dump({"n_expected": 2, "n_present": 2, "items": items, "note": "FAKE test manifest (corrupt checkpoints)"},
          open(f"{T}/manifest_fake.json", "w"), indent=1)
bad = json.loads(json.dumps(items)); bad[0]["ckpt_dir"] = f"{T}/does_not_exist/epoch_ckpt/e004"
json.dump({"n_expected": 2, "n_present": 2, "items": bad, "note": "FAKE manifest with a nonexistent path"},
          open(f"{T}/manifest_fakepath.json", "w"), indent=1)
PYEOF
"$PY" make_pins_wd.py --manifest "$T/manifest_fake.json" --batches_dir batches --out "$T/pins_fake.json" > /dev/null
"$PY" make_pins_wd.py --manifest "$T/manifest_fakepath.json" --batches_dir batches --out "$T/pins_fakepath.json" > /dev/null
"$PY" - "$T" <<'PYEOF'
import json, sys
T = sys.argv[1]; p = json.load(open(f"{T}/pins_fake.json")); p["sources"]["stageWD/wdiag.py"] = "0" * 64
json.dump(p, open(f"{T}/pins_badsha.json", "w"), indent=1)
PYEOF
L() { local name="$1"; shift; timeout --kill-after=30 900 "$PY" run_production.py "$@" > "$T/$name.log" 2>&1; echo "$name rc=$?" >> "$T/rc.txt"; }
: > "$T/rc.txt"
L L1_dryrun_real --pins PINS_WD.json --out_dir "$T/out_L1_real" --timeout_s 900 --dry_run
L L2_fake_path --pins "$T/pins_fakepath.json" --out_dir "$T/out_L2" --timeout_s 900
L L3_failing_fake_ckpt --pins "$T/pins_fake.json" --out_dir "$T/out_L3" --timeout_s 900
mkdir -p "$T/out_L4"; printf 'existing\n' > "$T/out_L4/summary.json"; H4=$(sha256sum "$T/out_L4/summary.json" | cut -c1-64)
L L4_outdir_exists --pins "$T/pins_fake.json" --out_dir "$T/out_L4" --timeout_s 900
L L5_pin_mismatch --pins "$T/pins_badsha.json" --out_dir "$T/out_L5" --timeout_s 900
L L6_dryrun_fake --pins "$T/pins_fake.json" --out_dir "$T/out_L6" --timeout_s 900 --dry_run
"$PY" - "$T" "$H4" <<'PYEOF'
import hashlib, json, os, sys
T, H4 = sys.argv[1], sys.argv[2]
rc = dict(l.strip().split(" rc=") for l in open(f"{T}/rc.txt") if l.strip())
log = lambda n: open(f"{T}/{n}.log").read()
res = {}
res["L1 dry-run on the real pins: rc 0, 14 planned commands, nothing written"] = (
    rc["L1_dryrun_real"] == "0" and log("L1_dryrun_real").count("DRY-RUN would run:") == 14 and not os.path.exists(f"{T}/out_L1_real"))
res["L2 nonexistent checkpoint path: pre-flight refusal rc 2, no output dir"] = (
    rc["L2_fake_path"] == "2" and "REFUSED (pre-flight)" in log("L2_fake_path") and not os.path.exists(f"{T}/out_L2"))
s3 = json.load(open(f"{T}/out_L3/summary.json")) if os.path.exists(f"{T}/out_L3/summary.json") else {}
it = s3.get("items", [{}, {}])
res["L3 corrupt checkpoint: stops at item 1 (rc 1), item 2 not run, no output json, no retry"] = (
    rc["L3_failing_fake_ckpt"] == "1" and s3.get("status") == "stopped_at_failure" and it[0].get("status") == "failed"
    and it[0].get("rc") not in (None, 0) and it[1].get("status") == "not_run"
    and not os.path.exists(f"{T}/out_L3/CPD_flickr25k_e004.json") and not os.path.exists(f"{T}/out_L3/CPD_flickr25k_e009.log")
    and log("L3_failing_fake_ckpt").count("[1/2]") == 0)
res["L4 existing output dir: refusal rc 2, existing file byte-identical"] = (
    rc["L4_outdir_exists"] == "2" and hashlib.sha256(open(f"{T}/out_L4/summary.json", "rb").read()).hexdigest() == H4
    and sorted(os.listdir(f"{T}/out_L4")) == ["summary.json"])
res["L5 pinned wdiag.py sha mismatch: refusal rc 2, no output dir"] = (
    rc["L5_pin_mismatch"] == "2" and "pinned source changed" in log("L5_pin_mismatch") and not os.path.exists(f"{T}/out_L5"))
res["L6 dry-run on the fake manifest: rc 0, 2 planned commands, nothing written"] = (
    rc["L6_dryrun_fake"] == "0" and log("L6_dryrun_fake").count("DRY-RUN would run:") == 2 and not os.path.exists(f"{T}/out_L6"))
for k, v in res.items():
    print(("PASS " if v else "FAIL ") + k)
print("rc:", rc, "| L3 item 1 rc", it[0].get("rc"), "status", it[0].get("status"), "| item 2", it[1].get("status"))
json.dump({"tests": res, "rc": rc, "L3_summary": s3}, open(f"{T}/RESULT.json", "w"), indent=1, allow_nan=False)
sys.exit(0 if all(res.values()) else 1)
PYEOF
echo "tests_launcher rc=$? dir=$T"
