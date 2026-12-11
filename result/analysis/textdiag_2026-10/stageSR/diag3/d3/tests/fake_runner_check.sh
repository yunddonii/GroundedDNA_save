#!/usr/bin/env bash
# Fake-runner check for run_d3.sh: a copy of the REAL runner with only D= and MAN_SHA= changed, pointing at a scratch folder
# whose d3_shift.py is a stub (exit code from $STUB_RC). Cases: normal (0 -> 0), tool refusal (1 -> 1), output exists (4),
# pins broken (3), manifest sha differs (7), post-run pin change (12). Usage: fake_runner_check.sh <scratch dir>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/d3/run_d3.sh
S=${1:?scratch dir}
fail=0
setup() {
  rm -rf "$S"; mkdir -p "$S"
  cat > "$S/d3_shift.py" <<'PY'
import os, sys
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_TOUCH_PIN"):
    open(os.path.join(os.path.dirname(out), "d3_shift.py"), "a").write("# changed during run\n")
if int(os.environ.get("STUB_RC", "0")) == 0:
    os.makedirs(out); open(os.path.join(out, "D3_shift.json"), "w").write("{}")
sys.exit(int(os.environ.get("STUB_RC", "0")))
PY
  echo '{"schema":"d3_manifest/1","rows":[]}' > "$S/d3_manifest.json"
  local ms; ms=$(sha256sum "$S/d3_manifest.json" | cut -d' ' -f1)
  sed -e "s|^D=.*|D=$S|" -e "s|^MAN_SHA=.*|MAN_SHA=$ms|" "$REAL" > "$S/run_d3.sh"
  diff <(sed -e '/^D=/d' -e '/^MAN_SHA=/d' "$REAL") <(sed -e '/^D=/d' -e '/^MAN_SHA=/d' "$S/run_d3.sh") > /dev/null \
    || { echo "copy differs beyond D= / MAN_SHA="; exit 2; }
  sha256sum "$S/d3_shift.py" "$S/d3_manifest.json" > "$S/PINS_D3.txt"
}
expect() { local name=$1 want=$2 got=$3; if [ "$got" = "$want" ]; then echo "PASS $name rc=$got"; else echo "FAIL $name rc=$got want=$want"; fail=1; fi; }
setup; STUB_RC=0 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect normal 0 $?
setup; STUB_RC=1 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect tool_refusal 1 $?
setup; mkdir "$S/out_d3_s42"; STUB_RC=0 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect output_exists 4 $?
setup; echo "# x" >> "$S/d3_shift.py"; STUB_RC=0 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect pins_broken 3 $?
setup; echo " " >> "$S/d3_manifest.json"; sha256sum "$S/d3_shift.py" "$S/d3_manifest.json" > "$S/PINS_D3.txt"; STUB_RC=0 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect manifest_sha 7 $?
setup; STUB_TOUCH_PIN=1 STUB_RC=0 bash "$S/run_d3.sh" > "$S/log" 2>&1; expect postrun_pin_change 12 $?
rm -rf "$S"
exit $fail
