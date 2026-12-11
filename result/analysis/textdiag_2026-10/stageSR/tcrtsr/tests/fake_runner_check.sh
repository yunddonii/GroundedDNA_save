#!/usr/bin/env bash
# Fake-runner check for run_tcrtsr.sh: a copy of the REAL runner with only T= S= TD= MAN_SHA= changed (diff checked) in a scratch tree
# whose tools are stubs (stageRA/postbio_score.py, stageSR/sr_score.py, tcrtsr_check.py, tcrtsr_table.py) driven by STUB_FAIL; the
# extraction stub counts its calls in $F/extract_calls. Last two cases use the REAL tcrtsr_check.py on a real-format manifest:
# a stale checkpoint record in the LAST entry (and, separately, in the first) must stop at the static check with ZERO extractions.
# Usage: fake_runner_check.sh <scratch dir>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/run_tcrtsr.sh
REALCHECK=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/tcrtsr_check.py
REALMAN=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/tcrtsr_manifest.py
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
F=${1:?scratch dir}; fail=0
stubs() {
  mkdir -p "$F/stageRA" "$F/stageSR/tcrtsr"
  cat > "$F/stageRA/postbio_score.py" <<PY
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
open("$F/extract_calls", "a").write(out + "\n")
if os.environ.get("STUB_FAIL") == "extract":
    sys.exit(3)
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "wb").write(b"npz"); json.dump({}, open(os.path.splitext(out)[0] + ".json", "w"))
PY
  cat > "$F/stageSR/sr_score.py" <<'PY'
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
if "--compat" in sys.argv and os.environ.get("STUB_FAIL") == "compat":
    sys.exit(4)
if "--baseline" in sys.argv and os.environ.get("STUB_FAIL") == "score":
    sys.exit(5)
json.dump({}, open(out, "w"))
PY
  cat > "$T/tcrtsr_table.py" <<PY
import os, sys
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_FAIL") == "table":
    sys.exit(2)
if os.environ.get("STUB_FAIL") == "touchpin":
    open("$T/tcrtsr_table.py", "a").write("# changed during run\n")
open(out, "w").write("table")
PY
}
stub_check() {
  cat > "$T/tcrtsr_check.py" <<'PY'
import os, sys, json
cmd = sys.argv[1]
if cmd == "static":
    sys.exit(1 if os.environ.get("STUB_FAIL") == "static" else 0)
if cmd == "entry":
    sys.exit(1 if os.environ.get("STUB_FAIL") == "entry" else 0)
if cmd == "verify":
    if os.environ.get("STUB_FAIL") == "verify":
        sys.exit(1)
    json.dump({"pass": True}, open(sys.argv[8], "w"))
sys.exit(0)
PY
}
stub_manifest() {
  "$PY" - "$T/tcrtsr_manifest.json" "$T/out/codes" <<'PY'
import json, sys
man, oc = sys.argv[1], sys.argv[2]
E = [{"name": "CTRL_s42_e044", "arm": "CTRL", "seed": 42, "epoch": 44, "epoch_dir": "/x", "out_npz": f"{oc}/e044/CTRL_coco_s42.npz",
      "timeout_s": 60, "threads": 1, "reference": {"kind": "attempt2_code_gate", "legacy_mAP_at_R": 0.5}}]
for ep in (44, 19, 4):
    for s in (42, 43, 44):
        for a in ("BASE", "TC"):
            E.append({"name": f"{a}_s{s}_e{ep:03d}", "arm": a, "seed": s, "epoch": ep, "epoch_dir": "/y",
                      "out_npz": f"{oc}/e{ep:03d}/{a}_coco_s{s}.npz", "timeout_s": 60, "threads": 1, "reference": {"kind": "new_run"}})
json.dump({"schema": "tcrtsr_manifest/1", "entries": E}, open(man, "w"))
PY
}
finish() {   # copy the real runner with the four path / sha lines replaced; pins over the stage files
  local ms; ms=$(sha256sum "$T/tcrtsr_manifest.json" | cut -d' ' -f1)
  sed -e "s|^T=.*|T=$T|" -e "s|^S=.*|S=$F/stageSR|" -e "s|^TD=.*|TD=$F|" -e "s|^MAN_SHA=.*|MAN_SHA=$ms|" "$REAL" > "$T/run_tcrtsr.sh"
  diff <(sed -e '/^T=/d' -e '/^S=/d' -e '/^TD=/d' -e '/^MAN_SHA=/d' "$REAL") <(sed -e '/^T=/d' -e '/^S=/d' -e '/^TD=/d' -e '/^MAN_SHA=/d' "$T/run_tcrtsr.sh") \
    > /dev/null || { echo "copy differs beyond T= / S= / TD= / MAN_SHA="; exit 2; }
  echo '{"sources": {}}' > "$T/PINS_TCRTSR.json"
  sha256sum "$T/tcrtsr_check.py" "$T/tcrtsr_table.py" "$T/tcrtsr_manifest.json" "$T/PINS_TCRTSR.json" ${EXTRA_PINS:-} > "$T/PINS_TCRTSR.txt"   # absolute: the runner cd-s to TD
}
setup() { rm -rf "$F"; mkdir -p "$F"; T=$F/stageSR/tcrtsr; stubs; stub_check; stub_manifest; EXTRA_PINS= finish; : > "$F/extract_calls"; }
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
calls() { local n; n=$(grep -c . "$F/extract_calls" 2>/dev/null); n=${n:-0}; if [ "$n" = "$2" ]; then echo "PASS $1_extractions=$n"; else echo "FAIL $1_extractions=$n want=$2"; fail=1; fi; }
run() { STUB_FAIL=$1 bash "$T/run_tcrtsr.sh" > "$F/log" 2>&1; }
setup; run "";        expect normal 0 $?; calls normal 19
  n=$(ls $T/out/TCRTSR_TABLE_e0{44,19,04}.md 2>/dev/null | wc -l); [ "$n" = 3 ] && echo "PASS normal_three_tables" || { echo "FAIL normal_three_tables n=$n"; fail=1; }
setup; echo "# x" >> "$T/tcrtsr_check.py"; run ""; expect pins 3 $?; calls pins 0
setup; echo " " >> "$T/tcrtsr_manifest.json"; sha256sum "$T/tcrtsr_check.py" "$T/tcrtsr_table.py" "$T/tcrtsr_manifest.json" "$T/PINS_TCRTSR.json" > "$T/PINS_TCRTSR.txt"; run ""; expect manifest_sha 2 $?; calls manifest_sha 0
setup; mkdir "$T/out"; run ""; expect output_exists 4 $?; calls output_exists 0
setup; run static;    expect static 5 $?; calls static 0
setup; run entry;     expect entry 5 $?; calls entry 0
setup; run extract;   expect extraction 10 $?; calls extraction 1
setup; run compat;    expect compat 11 $?; calls compat 1
setup; run verify;    expect verify 12 $?; calls verify 1
setup; run score;     expect scoring 13 $?; calls scoring 7
setup; run table;     expect table 14 $?; calls table 7
setup; run touchpin;  expect postrun_pin_change 12 $?; calls postrun_pin_change 19
# REAL tcrtsr_check.py static on a real-format manifest (synthetic run dirs and files)
real_setup() {
  rm -rf "$F"; mkdir -p "$F"; T=$F/stageSR/tcrtsr; stubs; cp "$REALCHECK" "$T/tcrtsr_check.py"
  "$PY" - "$F" "$REALMAN" "$1" <<'PY'
import hashlib, importlib.util, json, os, sys
F, realman, stale = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("M", realman); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
T = os.path.join(F, "stageSR", "tcrtsr"); res = os.path.join(F, "res"); os.makedirs(res)
E, pins = [], []
for a in ("BASE", "TC"):
    rd = os.path.join(res, f"261127+mscoco_setting1_td1_coco_X{a}_s42+bs+64+e+60+proj_lr+0.001"); os.makedirs(rd)
    open(os.path.join(rd, "config.pt"), "wb").write(a.encode())
    for ep in (44, 19, 4):
        d = os.path.join(rd, "epoch_ckpt", f"e{ep:03d}"); os.makedirs(d); ck = os.path.join(d, "model_state_dict.pth")
        open(ck, "wb").write(f"{a}{ep}".encode()); open(os.path.join(d, "args.txt"), "w").write(a)
        json.dump({"checkpoint_epoch_zero_based": ep, "checkpoint_sha256": sha(ck), "checkpoint_path": ck}, open(ck + ".runtime.json", "w"))
for ep in (44, 19, 4):
    for a in ("BASE", "TC"):
        rd = os.path.join(res, f"261127+mscoco_setting1_td1_coco_X{a}_s42+bs+64+e+60+proj_lr+0.001")
        e = M.entry(a, 42, ep, rd, os.path.join(T, "out", "codes")); e["reference"] = {"kind": "new_run"}; E.append(e)
        pins += [e[k] for k in ("checkpoint", "runtime", "args", "config")]
idx = {"last": len(E) - 1, "first": 0}[stale]
E[idx]["checkpoint_sha256"] = "0" * 64
json.dump({"schema": "tcrtsr_manifest/1", "entries": E}, open(os.path.join(T, "tcrtsr_manifest.json"), "w"))
open(os.path.join(F, "pinlist"), "w").write("\n".join(sorted(set(pins))) + "\n")
PY
  EXTRA_PINS="$(tr '\n' ' ' < $F/pinlist)" finish; : > "$F/extract_calls"
}
real_setup last;  run ""; expect real_static_stale_last_entry 5 $?;  calls real_static_stale_last_entry 0
  grep -q "REFUSED" "$F/log" && echo "PASS real_static_names_the_entry" || { echo "FAIL real_static_names_the_entry"; fail=1; }
real_setup first; run ""; expect real_static_stale_first_entry 5 $?; calls real_static_stale_first_entry 0
rm -rf "$F"
exit $fail
