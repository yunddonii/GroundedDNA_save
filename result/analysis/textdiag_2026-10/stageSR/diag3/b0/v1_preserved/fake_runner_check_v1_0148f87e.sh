#!/usr/bin/env bash
# Fake-runner check for run_b0.sh: a copy of the REAL runner with only D= changed, pointing at a scratch folder whose
# b0_target.py is a stub (exit code from $STUB_RC). Cases: normal (0), tool refusal (1), output exists (4), pins broken (3),
# pin changed during the run (12). Usage: fake_runner_check.sh <scratch dir>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/diag3/b0/run_b0.sh
S=${1:?scratch dir}
fail=0
setup() {
  rm -rf "$S"; mkdir -p "$S"
  cat > "$S/b0_target.py" <<'PY'
import json, os, sys
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_TOUCH_PIN"):
    open(os.path.join(os.path.dirname(os.path.dirname(out)), "b0_target.py"), "a").write("# changed during run\n")
if int(os.environ.get("STUB_RC", "0")) == 0:
    json.dump({"imported_tree_sources": {}}, open(out, "w"))
sys.exit(int(os.environ.get("STUB_RC", "0")))
PY
  sed -e "s|^D=.*|D=$S|" "$REAL" > "$S/run_b0.sh"
  diff <(sed -e '/^D=/d' "$REAL") <(sed -e '/^D=/d' "$S/run_b0.sh") > /dev/null || { echo "copy differs beyond D="; exit 2; }
  sha256sum "$S/b0_target.py" > "$S/PINS_B0.txt"
}
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
setup; STUB_RC=0 bash "$S/run_b0.sh" > "$S/log" 2>&1; expect normal 0 $?
setup; STUB_RC=1 bash "$S/run_b0.sh" > "$S/log" 2>&1; expect tool_refusal 1 $?
setup; mkdir "$S/out_b0_s42"; STUB_RC=0 bash "$S/run_b0.sh" > "$S/log" 2>&1; expect output_exists 4 $?
setup; echo "# x" >> "$S/b0_target.py"; STUB_RC=0 bash "$S/run_b0.sh" > "$S/log" 2>&1; expect pins_broken 3 $?
setup; STUB_TOUCH_PIN=1 STUB_RC=0 bash "$S/run_b0.sh" > "$S/log" 2>&1; expect postrun_pin_change 12 $?
rm -rf "$S"
exit $fail
