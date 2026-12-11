#!/usr/bin/env bash
# Fake-runner check for run_vb2d0_sr.sh (adapted from stageSR/tcrtsr/tests/fake_runner_check.sh): a copy of the REAL runner with only
# T= S= TD= MAN_SHA= changed (diff checked) in a scratch tree whose tools are stubs (stageRA/postbio_score.py, stageSR/sr_score.py,
# vb2d0_sr_check.py, vb2d0_sr_table.py) driven by STUB_FAIL; the extraction stub counts its calls in $F/extract_calls and the scoring
# stub in $F/score_calls. The last two cases use the REAL vb2d0_sr_check.py on a real-format manifest (built with the real
# vb2d0_sr_manifest.entry on synthetic run dirs): a stale checkpoint record in the LAST entry (and, separately, in the first) must stop
# at the static check with ZERO extractions.   Usage: fake_runner_check.sh <scratch dir>
set -u
SR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/sr
REAL=$SR/run_vb2d0_sr.sh; REALCHECK=$SR/vb2d0_sr_check.py; REALMAN=$SR/vb2d0_sr_manifest.py
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
F=${1:?scratch dir}; fail=0
stubs() {
  mkdir -p "$F/stageRA" "$F/stageSR" "$T"
  cat > "$F/stageRA/postbio_score.py" <<PY
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
open("$F/extract_calls", "a").write(out + "\n")
if os.environ.get("STUB_FAIL") == "extract":
    sys.exit(3)
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "wb").write(b"npz"); json.dump({}, open(os.path.splitext(out)[0] + ".json", "w"))
PY
  cat > "$F/stageSR/sr_score.py" <<PY
import os, sys, json
out = sys.argv[sys.argv.index("--out") + 1]
if "--compat" in sys.argv:
    assert "--expect" in sys.argv and float(sys.argv[sys.argv.index("--expect") + 1]) > 0
    if os.environ.get("STUB_FAIL") == "compat":
        sys.exit(4)
if "--baseline" in sys.argv:
    open("$F/score_calls", "a").write(out + "\n")
    if os.environ.get("STUB_FAIL") == "score":
        sys.exit(5)
json.dump({}, open(out, "w"))
PY
  cat > "$T/vb2d0_sr_table.py" <<PY
import os, sys
out = sys.argv[sys.argv.index("--out") + 1]
if os.environ.get("STUB_FAIL") == "table":
    sys.exit(2)
if os.environ.get("STUB_FAIL") == "touchpin":
    open("$T/vb2d0_sr_table.py", "a").write("# changed during run\n")
open(out, "w").write("table")
PY
}
stub_check() {
  cat > "$T/vb2d0_sr_check.py" <<'PY'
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
  "$PY" - "$T/vb2d0_sr_manifest.json" "$T/out/codes" <<'PY'
import json, sys
man, oc = sys.argv[1], sys.argv[2]
E = [{"name": "CTRL_coco_s42_e044", "arm": "CTRL", "dataset": "coco", "epoch": 44, "epoch_dir": "/x", "out_npz": f"{oc}/coco/CTRL_coco_s42.npz",
      "timeout_s": 60, "threads": 1, "reference": {"kind": "attempt2_code_gate", "legacy_mAP_at_R": 0.5}}]
for ds, ep in (("coco", 44), ("nus", 9), ("flickr", 9)):
    for a in ("FZ", "VB2", "VB2D0"):
        E.append({"name": f"{a}_{ds}_s42_e{ep:03d}", "arm": a, "dataset": ds, "epoch": ep, "epoch_dir": "/y",
                  "out_npz": f"{oc}/{ds}/{a}_{ds}_s42.npz", "timeout_s": 60, "threads": 1,
                  "reference": {"kind": "mideval_gate", "eval_mAP_at_R": 0.6}})
json.dump({"schema": "vb2d0_sr_manifest/1", "entries": E}, open(man, "w"))
PY
}
finish() {   # copy the real runner with the four path / sha lines replaced; pins over the stage files
  local ms; ms=$(sha256sum "$T/vb2d0_sr_manifest.json" | cut -d' ' -f1)
  sed -e "s|^T=.*|T=$T|" -e "s|^S=.*|S=$F/stageSR|" -e "s|^TD=.*|TD=$F|" -e "s|^MAN_SHA=.*|MAN_SHA=$ms|" "$REAL" > "$T/run_vb2d0_sr.sh"
  diff <(sed -e '/^T=/d' -e '/^S=/d' -e '/^TD=/d' -e '/^MAN_SHA=/d' "$REAL") <(sed -e '/^T=/d' -e '/^S=/d' -e '/^TD=/d' -e '/^MAN_SHA=/d' "$T/run_vb2d0_sr.sh") \
    > /dev/null || { echo "copy differs beyond T= / S= / TD= / MAN_SHA="; exit 2; }
  echo '{"sources": {}}' > "$T/PINS_VB2D0_SR.json"
  sha256sum "$T/vb2d0_sr_check.py" "$T/vb2d0_sr_table.py" "$T/vb2d0_sr_manifest.json" "$T/PINS_VB2D0_SR.json" ${EXTRA_PINS:-} > "$T/PINS_VB2D0_SR.txt"
}
setup() { rm -rf "$F"; mkdir -p "$F"; T=$F/sr; stubs; stub_check; stub_manifest; EXTRA_PINS= finish; : > "$F/extract_calls"; : > "$F/score_calls"; }
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
calls() { local n; n=$(grep -c . "$F/extract_calls" 2>/dev/null); n=${n:-0}; if [ "$n" = "$2" ]; then echo "PASS $1_extractions=$n"; else echo "FAIL $1_extractions=$n want=$2"; fail=1; fi; }
scores() { local n; n=$(grep -c . "$F/score_calls" 2>/dev/null); n=${n:-0}; if [ "$n" = "$2" ]; then echo "PASS $1_scorings=$n"; else echo "FAIL $1_scorings=$n want=$2"; fail=1; fi; }
run() { STUB_FAIL=$1 bash "$T/run_vb2d0_sr.sh" > "$F/log" 2>&1; }
setup; run "";        expect normal 0 $?; calls normal 10; scores normal 6
  [ -f "$T/out/VB2D0_SR_TABLE.md" ] && echo "PASS normal_table" || { echo "FAIL normal_table"; fail=1; }
  n=$(ls $T/out/score/{coco,nus,flickr}_VB2D0_vs_{VB2,FZ}_s42.json 2>/dev/null | wc -l); [ "$n" = 6 ] && echo "PASS normal_six_scorings" || { echo "FAIL normal_six_scorings n=$n"; fail=1; }
  [ "$(head -1 $F/extract_calls)" = "$T/out/codes/coco/CTRL_coco_s42.npz" ] && echo "PASS ctrl_runs_first" || { echo "FAIL ctrl_runs_first"; fail=1; }
  [ "$(ls $T/out/verify/*_verify.json | wc -l)" = 10 ] && echo "PASS normal_ten_verify_records" || { echo "FAIL normal_ten_verify_records"; fail=1; }
setup; echo "# x" >> "$T/vb2d0_sr_check.py"; run ""; expect pins 3 $?; calls pins 0
setup; echo " " >> "$T/vb2d0_sr_manifest.json"; sha256sum "$T/vb2d0_sr_check.py" "$T/vb2d0_sr_table.py" "$T/vb2d0_sr_manifest.json" "$T/PINS_VB2D0_SR.json" > "$T/PINS_VB2D0_SR.txt"; run ""; expect manifest_sha 2 $?; calls manifest_sha 0
setup; mkdir "$T/out"; run ""; expect output_exists 4 $?; calls output_exists 0
setup; run static;    expect static 5 $?; calls static 0
setup; run entry;     expect entry 5 $?; calls entry 0
setup; run extract;   expect extraction 10 $?; calls extraction 1; scores extraction 0
setup; run compat;    expect compat 11 $?; calls compat 1; scores compat 0
setup; run verify;    expect verify 12 $?; calls verify 1; scores verify 0
setup; run score;     expect scoring 13 $?; calls scoring 10; scores scoring 1
setup; run table;     expect table 14 $?; calls table 10; scores table 6
setup; run touchpin;  expect postrun_pin_change 12 $?; calls postrun_pin_change 10
# REAL vb2d0_sr_check.py static on a real-format manifest (synthetic run dirs and files)
real_setup() {
  rm -rf "$F"; mkdir -p "$F"; T=$F/sr; stubs; cp "$REALCHECK" "$T/vb2d0_sr_check.py"
  "$PY" - "$F" "$REALMAN" "$1" <<'PY'
import hashlib, importlib.util, json, os, sys
F, realman, stale = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("M", realman); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
T = os.path.join(F, "sr"); res = os.path.join(F, "res"); os.makedirs(res)
E, pins = [], []
for seg, ds, ep, nq, ng in (("mscoco", "coco", 44, 1000, 9000), ("nuswide", "nus", 9, 1050, 9450), ("flickr25k", "flickr", 9, 500, 4500)):
    for a in ("FZ", "VB2", "VB2D0"):
        rd = os.path.join(res, f"261127+{seg}_setting1_td1_x_{a}_s42+bs+64+e+60+proj_lr+0.001")
        d = os.path.join(rd, "epoch_ckpt", f"e{ep:03d}"); os.makedirs(d); ck = os.path.join(d, "model_state_dict.pth")
        open(os.path.join(rd, "config.pt"), "wb").write(a.encode()); open(ck, "wb").write(f"{a}{ds}".encode())
        open(os.path.join(d, "args.txt"), "w").write(a)
        json.dump({"checkpoint_epoch_zero_based": ep, "checkpoint_sha256": sha(ck), "checkpoint_path": ck}, open(ck + ".runtime.json", "w"))
        e = M.entry(f"{a}_{ds}_s42_e{ep:03d}", a, ds, ep, rd, nq, ng, 60, os.path.join(T, "out", "codes", ds, f"{a}_{ds}_s42.npz"))
        mv = os.path.join(rd, "mideval.json"); json.dump({"result_dir": d, "epoch": ep, "eval_mAP_at_R": 0.6}, open(mv, "w"))
        e["reference"] = {"kind": "mideval_gate", "mideval": mv, "mideval_sha256": sha(mv), "eval_mAP_at_R": 0.6}
        E.append(e); pins += [e[k] for k in ("checkpoint", "runtime", "args", "config")] + [mv]
idx = {"last": len(E) - 1, "first": 0}[stale]
E[idx]["checkpoint_sha256"] = "0" * 64
json.dump({"schema": "vb2d0_sr_manifest/1", "entries": E}, open(os.path.join(T, "vb2d0_sr_manifest.json"), "w"))
open(os.path.join(F, "pinlist"), "w").write("\n".join(sorted(set(pins))) + "\n")
PY
  EXTRA_PINS="$(tr '\n' ' ' < $F/pinlist)" finish; : > "$F/extract_calls"; : > "$F/score_calls"
}
real_setup last;  run ""; expect real_static_stale_last_entry 5 $?;  calls real_static_stale_last_entry 0
  grep -q "REFUSED" "$F/log" && echo "PASS real_static_names_the_entry" || { echo "FAIL real_static_names_the_entry"; fail=1; }
real_setup first; run ""; expect real_static_stale_first_entry 5 $?; calls real_static_stale_first_entry 0
rm -rf "$F"
exit $fail
