#!/usr/bin/env bash
# Fake-runner check for run_tcsr.sh: a copy of the REAL runner with only T= and MAN_SHA= changed, placed at
# <scratch>/stageSR/tcsr inside a scratch tree whose tools are stubs (stageRA/postbio_score.py, stageSR/sr_score.py,
# stageSR/tcsr/tcsr_check.py, stageSR/tcsr/tcsr_table.py). STUB_FAIL picks the failing step. Cases: normal 0, pins 3,
# output exists 4, manifest sha 2, entry 5, extraction 10, compat 11, verify 12, scoring 13, table 14, post-run pin change 12,
# (v2) PINS_TCSR.json altered before the run 3, PINS_TCSR.json altered during the run 12.
# Usage: fake_runner_check.sh <scratch dir>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/run_tcsr.sh
R=${1:?scratch dir}
fail=0
setup() {
  rm -rf "$R"; mkdir -p "$R/stageRA" "$R/stageSR/tcsr"
  T="$R/stageSR/tcsr"
  cat > "$R/stageRA/postbio_score.py" <<'PY'
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_FAIL") == "extract":
    sys.exit(3)
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "wb").write(b"npz")
json.dump({}, open(os.path.splitext(out)[0] + ".json", "w"))
PY
  cat > "$R/stageSR/sr_score.py" <<'PY'
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
if "--compat" in sys.argv and os.environ.get("STUB_FAIL") == "compat":
    sys.exit(4)
if "--baseline" in sys.argv and os.environ.get("STUB_FAIL") == "score":
    sys.exit(5)
json.dump({}, open(out, "w"))
PY
  cat > "$T/tcsr_check.py" <<'PY'
import os, sys, json
cmd = sys.argv[1]
if cmd == "entry" and os.environ.get("STUB_FAIL") == "entry":
    sys.exit(1)
if cmd == "verify":
    if os.environ.get("STUB_FAIL") == "verify":
        sys.exit(1)
    json.dump({"pass": True}, open(sys.argv[8], "w"))
sys.exit(0)
PY
  cat > "$T/tcsr_table.py" <<'PY'
import os, sys
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_FAIL") == "table":
    sys.exit(2)
if os.environ.get("STUB_FAIL") == "touchpin":
    open(os.path.join(os.path.dirname(os.path.dirname(out)), "tcsr_check.py"), "a").write("# changed during run\n")
if os.environ.get("STUB_FAIL") == "touchjson":
    open(os.path.join(os.path.dirname(os.path.dirname(out)), "PINS_TCSR.json"), "w").write('{"sources": {"/x": "y"}}')
open(out, "w").write("table")
PY
  cat > "$T/tcsr_manifest.json" <<EOF
{"schema": "tcsr_manifest/1", "entries": [
 {"name": "CTRL_s42", "epoch_dir": "/x", "out_npz": "$T/out/codes/CTRL_coco_s42.npz", "timeout_s": 60, "threads": 1,
  "reference": {"kind": "attempt2_code_gate", "legacy_mAP_at_R": 0.5}},
 {"name": "TC_s42", "epoch_dir": "/y", "out_npz": "$T/out/codes/TC_coco_s42.npz", "timeout_s": 60, "threads": 1,
  "reference": {"kind": "none"}}]}
EOF
  local ms; ms=$(sha256sum "$T/tcsr_manifest.json" | cut -d' ' -f1)
  sed -e "s|^T=.*|T=$T|" -e "s|^MAN_SHA=.*|MAN_SHA=$ms|" "$REAL" > "$T/run_tcsr.sh"
  diff <(sed -e '/^T=/d' -e '/^MAN_SHA=/d' "$REAL") <(sed -e '/^T=/d' -e '/^MAN_SHA=/d' "$T/run_tcsr.sh") > /dev/null \
    || { echo "copy differs beyond T= / MAN_SHA="; exit 2; }
  echo '{"sources": {}}' > "$T/PINS_TCSR.json"
  sha256sum "$T/tcsr_check.py" "$T/tcsr_table.py" "$T/tcsr_manifest.json" "$T/PINS_TCSR.json" > "$T/PINS_TCSR.txt"
}
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
run() { STUB_FAIL=$1 bash "$R/stageSR/tcsr/run_tcsr.sh" > "$R/log" 2>&1; }
setup; run "";        expect normal 0 $?
setup; echo "# x" >> "$R/stageSR/tcsr/tcsr_check.py"; run ""; expect pins 3 $?
setup; mkdir "$R/stageSR/tcsr/out"; run ""; expect output_exists 4 $?
setup; echo " " >> "$R/stageSR/tcsr/tcsr_manifest.json"; sha256sum "$R/stageSR/tcsr/tcsr_check.py" "$R/stageSR/tcsr/tcsr_table.py" "$R/stageSR/tcsr/tcsr_manifest.json" "$R/stageSR/tcsr/PINS_TCSR.json" > "$R/stageSR/tcsr/PINS_TCSR.txt"; run ""; expect manifest_sha 2 $?
setup; echo '{"sources": {"/x": "y"}}' > "$R/stageSR/tcsr/PINS_TCSR.json"; run ""; expect json_tampered_before 3 $?
setup; run entry;     expect entry 5 $?
setup; run extract;   expect extraction 10 $?
setup; run compat;    expect compat 11 $?
setup; run verify;    expect verify 12 $?
setup; run score;     expect scoring 13 $?
setup; run table;     expect table 14 $?
setup; run touchpin;  expect postrun_pin_change 12 $?
setup; run touchjson; expect json_tampered_during 12 $?
rm -rf "$R"
exit $fail
