#!/usr/bin/env bash
# Fake-runner check for run_wx.sh: a copy of the REAL runner with only T= and MAN_SHA= changed (diff checked); wx_diag.py is a stub
# driven by STUB_FAIL and logging its calls to $T/calls. Each case expects one exit code and the right set of entries run.
# Usage: fake_runner_check.sh <scratch>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/wx/run_wx.sh
S=${1:?scratch}; fail=0
setup() {
  rm -rf "$S"; mkdir -p "$S"; T=$S
  cat > "$T/wx_diag.py" <<PY
import os, sys, json
cmd = sys.argv[1]; f = os.environ.get("STUB_FAIL", "")
open("$T/calls", "a").write(" ".join(sys.argv[1:4] if cmd != "real" else [cmd, sys.argv[-1]]) + "\n")
if cmd == "static":
    sys.exit(1 if f == "static" else 0)
if cmd == "ctrl_gate":
    sys.exit(1 if f == "gate" else 0)
if cmd == "real":
    e = sys.argv[-1]
    if f == "entry_" + e:
        sys.exit(1)
    if f == "touchpin" and e == "VTB2_flickr":
        open("$T/wx_diag.py", "a").write("# changed\n")
    json.dump({}, open("$T/out/WX_" + e + ".json", "w")); sys.exit(0)
PY
  echo '{"entries": []}' > "$T/wx_manifest.json"
  local ms; ms=$(sha256sum "$T/wx_manifest.json" | cut -d' ' -f1)
  sed -e "s|^T=.*|T=$T|" -e "s|^MAN_SHA=.*|MAN_SHA=$ms|" "$REAL" > "$T/run_wx.sh"
  diff <(sed -e '/^T=/d' -e '/^MAN_SHA=/d' "$REAL") <(sed -e '/^T=/d' -e '/^MAN_SHA=/d' "$T/run_wx.sh") > /dev/null || { echo "copy differs"; exit 2; }
  ( cd $T && sha256sum wx_diag.py wx_manifest.json > PINS_WX.txt ); : > "$T/calls"
}
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
ran() { local n; n=$(grep -c '^real' "$S/calls" 2>/dev/null); n=${n:-0}; [ "$n" = "$2" ] && echo "PASS $1_entries_run=$n" || { echo "FAIL $1_entries_run=$n want=$2"; fail=1; }; }
vtb() { local n; n=$(grep -c '^real VTB2' "$S/calls" 2>/dev/null); n=${n:-0}; [ "$n" = "$2" ] && echo "PASS $1_vtb2_run=$n" || { echo "FAIL $1_vtb2_run=$n want=$2"; fail=1; }; }
r() { env "$@" bash "$S/run_wx.sh" > "$S/log" 2>&1; }
setup; r STUB_FAIL=; expect normal 0 $?; ran normal 6; vtb normal 3
setup; echo x >> $S/wx_diag.py; r STUB_FAIL=; expect pins 3 $?; ran pins 0
setup; echo " " >> $S/wx_manifest.json; ( cd $S && sha256sum wx_diag.py wx_manifest.json > PINS_WX.txt ); r STUB_FAIL=; expect manifest_sha 2 $?; ran manifest_sha 0
setup; mkdir $S/out; r STUB_FAIL=; expect out_exists 4 $?; ran out_exists 0
setup; r STUB_FAIL=static; expect static 5 $?; ran static 0
setup; r STUB_FAIL=entry_CTRL_nus; expect ctrl_entry 10 $?; ran ctrl_entry 2; vtb ctrl_entry 0
setup; r STUB_FAIL=gate; expect ctrl_gate 11 $?; ran ctrl_gate 3; vtb ctrl_gate 0
setup; r STUB_FAIL=entry_VTB2_nus; expect vtb2_entry 10 $?; ran vtb2_entry 5
setup; r STUB_FAIL=touchpin; expect postrun_pins 12 $?; ran postrun_pins 6
rm -rf "$S"
exit $fail
