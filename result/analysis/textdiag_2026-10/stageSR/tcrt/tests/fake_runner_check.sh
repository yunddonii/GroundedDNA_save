#!/usr/bin/env bash
# (v2 2026-11-27: + ST= / V1PIN= substitution, stub smoke_gate.py, GPU index stub, four zero-cell refusal cases)
# Fake-runner check for run_tcrt.sh: a copy of the REAL runner with only T= R= WR= WD= changed (diff checked), in a scratch tree whose
# tools are stubs (gen_tcrt.py, check_tcrt.py, tau_evidence.py, the trainer command, stageWD/fidelity_harness.py) and whose PATH has stub
# nvidia-smi / df. STUB_FAIL / STUB_GPU / STUB_DF pick the failing step. Every case expects one exit code. Usage: fake_runner_check.sh <scratch>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt/run_tcrt.sh
S=${1:?scratch dir}; fail=0
setup() {
  rm -rf "$S"; mkdir -p "$S/tcrt/cmds" "$S/res" "$S/wtres" "$S/wd" "$S/bin"; T=$S/tcrt
  cat > "$S/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
case "${STUB_GPU:-}" in fail) exit 9;; esac
for a in "$@"; do case $a in --query-compute-apps=*) [ "${STUB_GPU:-}" = busy ] && echo "GPU-uuid-2"; exit 0;; --query-gpu=index) for k in 0 1 2 3 4 5; do echo "$k"; done; exit 0;; esac; done
i=0; for a in "$@"; do [ "$prev" = "-i" ] && i=$a; prev=$a; done; echo "GPU-uuid-$i"
SH
  cat > "$S/bin/df" <<'SH'
#!/usr/bin/env bash
echo "Avail"; [ "${STUB_DF:-}" = low ] && echo 1000 || echo 900000000
SH
  chmod +x "$S/bin/nvidia-smi" "$S/bin/df"
  cat > "$S/stub_train.py" <<PY
import os, sys
tag = sys.argv[sys.argv.index("--tag") + 1]
if os.environ.get("STUB_FAIL") == "cell" or (os.environ.get("STUB_FAIL") == "cell_s43" and tag.endswith("_s43")):
    sys.exit(3)
os.makedirs("$S/res/261126+mscoco_setting1_" + tag + "+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e004", exist_ok=True)
PY
  cat > "$T/gen_tcrt.py" <<'PY'
import os, sys
def smoke_tag():
    return "td1_coco_V6c1fK64apG0PSTC26SMK_s42"
if __name__ == "__main__" and sys.argv[1:] == ["--check"]:
    sys.exit(1 if os.environ.get("STUB_FAIL") == "construction" else 0)
PY
  cat > "$T/check_tcrt.py" <<PY
import json, os, sys
mode, out = sys.argv[1], sys.argv[2]
if os.environ.get("STUB_FAIL") == "checks":
    sys.exit(1)
if os.environ.get("STUB_FAIL") == "touchpin":
    open("$T/check_tcrt.py", "a").write("# changed during run\n")
if mode == "smoke":
    g = {"badguard": 60}.get(os.environ.get("STUB_GUARD", ""), 7200)
    json.dump({"guard_s": g}, open(os.path.join(out, "smoke_ok.json"), "w"))
sys.exit(0)
PY
  cat > "$T/tau_evidence.py" <<'PY'
import os, sys
sys.exit(1 if os.environ.get("STUB_FAIL") == "tau" else 0)
PY
  cat > "$T/smoke_gate.py" <<'PY'
import os, sys
sys.exit(1 if os.environ.get("STUB_FAIL") == "gate" else 0)
PY
  cat > "$S/wd/fidelity_harness.py" <<'PY'
import os, sys
sys.exit(4 if os.environ.get("STUB_FAIL") == "harness" else 0)
PY
  for t in td1_coco_V6c1fK64apG0PSTC26SMK_s42 td1_coco_V6c1fK64apG0PSB26_N44_s42 td1_coco_V6c1fK64apG0PSTC26_N44_s42 td1_coco_V6c1fK64apG0PSB26_N44_s43 \
           td1_coco_V6c1fK64apG0PSTC26_N44_s43 td1_coco_V6c1fK64apG0PSB26_N44_s44 td1_coco_V6c1fK64apG0PSTC26_N44_s44; do
    echo "python $S/stub_train.py --tag $t" > "$T/cmds/$t.cmd"; done
  sed -e "s|^T=.*|T=$T|" -e "s|^R=.*|R=$S/res; WR=$S/wtres|" -e "s|^WD=.*|WD=$S/wd|" -e "s|^ST=.*|ST=$S/st|" \
      -e "s|^V1PIN=.*|V1PIN=$T/v1pins.txt; V1SHA=x|" "$REAL" > "$T/run_tcrt.sh"
  diff <(sed -e '/^T=/d' -e '/^R=/d' -e '/^WD=/d' -e '/^ST=/d' -e '/^V1PIN=/d' "$REAL") \
       <(sed -e '/^T=/d' -e '/^R=/d' -e '/^WD=/d' -e '/^ST=/d' -e '/^V1PIN=/d' "$T/run_tcrt.sh") > /dev/null \
    || { echo "copy differs beyond T= / R= / WD= / ST= / V1PIN="; exit 2; }
  ( cd $T && sha256sum gen_tcrt.py check_tcrt.py tau_evidence.py smoke_gate.py cmds/*.cmd > PINS_TCRT.txt )
}
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
setup; env PATH="$S/bin:$PATH" bash "$S/tcrt/run_tcrt.sh" smoke 0 > "$S/log" 2>&1; expect smoke_normal 0 $?
setup; echo x >> $S/tcrt/check_tcrt.py; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_pins 3 $?
setup; mkdir -p $S/tcrt/out/smoke; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_out_exists 4 $?
setup; mkdir -p "$S/res/261120+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC26SMK_s42+bs+64+e+60+proj_lr+0.001"; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_rundir_exists 4 $?
setup; mkdir -p "$S/wtres/261120+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC26SMK_s42+bs+64+e+60+proj_lr+0.001"; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_wt_rundir_exists 4 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=construction bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_construction 5 $?
setup; env PATH="$S/bin:$PATH" STUB_DF=low bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_disk 6 $?
setup; env PATH="$S/bin:$PATH" STUB_GPU=busy bash $S/tcrt/run_tcrt.sh smoke 2 > $S/log 2>&1; expect smoke_gpu_busy 7 $?
setup; env PATH="$S/bin:$PATH" STUB_GPU=fail bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_gpu_query_fail 7 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=cell bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_cell 10 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=harness bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_harness 13 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=tau bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_tau 14 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=checks bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_checks 11 $?
setup; env PATH="$S/bin:$PATH" STUB_FAIL=touchpin bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; expect smoke_pin_change 12 $?
setup; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh smoke x > $S/log 2>&1; expect smoke_bad_gpu_arg 2 $?
# cells
cells_ready() { setup; env PATH="$S/bin:$PATH" STUB_GUARD="${1:-}" bash $S/tcrt/run_tcrt.sh smoke 0 > $S/log 2>&1; }
setup; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_no_smoke 8 $?
cells_ready badguard; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_bad_guard 8 $?
cells_ready; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; r=$?; expect cells_normal 0 $r
  n=$(ls -d $S/res/*_N44_s4* 2>/dev/null | wc -l); [ "$n" = 6 ] && echo "PASS cells_normal_six_run_dirs" || { echo "FAIL cells_normal_six_run_dirs n=$n"; fail=1; }
cells_ready; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4" > $S/log 2>&1; expect cells_five_gpus 2 $?
cells_ready; env PATH="$S/bin:$PATH" STUB_GPU=busy bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_gpu_busy 7 $?
  n=$(ls -d $S/res/*_N44_s4* 2>/dev/null | wc -l); [ "$n" = 0 ] && echo "PASS cells_gpu_busy_zero_cells" || { echo "FAIL cells_gpu_busy_zero_cells n=$n"; fail=1; }
cells_ready; mkdir -p "$S/res/261120+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC26_N44_s44+bs+64+e+60+proj_lr+0.001"; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_rundir_exists 4 $?
  n=$(ls -d $S/res/*_N44_s4[23]* 2>/dev/null | wc -l); [ "$n" = 0 ] && echo "PASS cells_rundir_exists_zero_cells" || { echo "FAIL cells_rundir_exists_zero_cells n=$n"; fail=1; }
cells_ready; env PATH="$S/bin:$PATH" STUB_FAIL=cell_s43 bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_one_cell_fails 10 $?
cells_ready; env PATH="$S/bin:$PATH" STUB_FAIL=checks bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_checks 11 $?
# (v2) distinct real GPU indices and the smoke gate: each refusal starts zero cells
zero() { n=$(ls -d $S/res/*_N44_s4* 2>/dev/null | wc -l); [ "$n" = 0 ] && echo "PASS $1_zero_cells" || { echo "FAIL $1_zero_cells n=$n"; fail=1; }; }
cells_ready; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 4" > $S/log 2>&1; expect cells_duplicate_gpu 2 $?; zero cells_duplicate_gpu
cells_ready; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 9" > $S/log 2>&1; expect cells_not_a_gpu_index 2 $?; zero cells_not_a_gpu_index
cells_ready; env PATH="$S/bin:$PATH" bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 x" > $S/log 2>&1; expect cells_non_integer_gpu 2 $?; zero cells_non_integer_gpu
cells_ready; env PATH="$S/bin:$PATH" STUB_FAIL=gate bash $S/tcrt/run_tcrt.sh cells "0 1 2 3 4 5" > $S/log 2>&1; expect cells_smoke_gate_fails 8 $?; zero cells_smoke_gate_fails
rm -rf "$S"
exit $fail
