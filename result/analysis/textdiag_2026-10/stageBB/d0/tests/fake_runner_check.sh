#!/usr/bin/env bash
# Fake-runner check for run_vb2d0.sh: a copy of the REAL runner with only TD= R=/C= REPLY= ST= changed (diff checked), in a scratch tree
# whose trainer / scorers / checker are stubs and whose PATH has stub nvidia-smi / df. Focus: the copied smoke / cells flow and the two
# new cells gates (three DISTINCT real GPU indices; smoke_ok only through --resolve-smoke-ok). Each case expects one exit code and, for the
# cells refusals, ZERO started cells. Usage: fake_runner_check.sh <scratch>
set -u
REAL=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/run_vb2d0.sh
S=${1:?scratch}; fail=0
setup() {
  rm -rf "$S"; mkdir -p "$S/td/stageBB/d0/cmds" "$S/td/stageRA" "$S/td/stagePD" "$S/td/stageV7" "$S/res" "$S/cache" "$S/bin" "$S/st"
  TD=$S/td; O=$TD/stageBB/d0
  cat > "$S/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
case "${STUB_GPU:-}" in fail) exit 9;; esac
for a in "$@"; do case $a in --query-compute-apps=*) [ "${STUB_GPU:-}" = busy ] && echo "GPU-uuid-1"; exit 0;; --query-gpu=index) for k in 0 1 2 3 4 5; do echo "$k"; done; exit 0;; esac; done
prev=; i=0; for a in "$@"; do [ "$prev" = "-i" ] && i=$a; prev=$a; done; echo "GPU-uuid-$i"
SH
  cat > "$S/bin/df" <<'SH'
#!/usr/bin/env bash
echo Avail; echo 900000000
SH
  chmod +x "$S/bin/nvidia-smi" "$S/bin/df"
  cat > "$S/train_stub.py" <<PY
import os, sys
tag = sys.argv[sys.argv.index("--tag") + 1]
if os.environ.get("STUB_FAIL") == "cell" or (os.environ.get("STUB_FAIL") == "cell_nus" and "_nus_" in tag):
    sys.exit(3)
d = "$S/res/261127+x_" + tag + "+bs+64+e+60+proj_lr+0.001"
for e in ("e009", "e044"):
    os.makedirs(d + "/epoch_ckpt/" + e, exist_ok=True); open(d + "/epoch_ckpt/" + e + "/model_state_dict.pth", "w").write("x"); open(d + "/epoch_ckpt/" + e + "/args.txt", "w").write("x")
open(d + "/model_state_dict.pth", "w").write("x"); open(d + "/args.txt", "w").write("x")
PY
  for t in td1_flickr_V6fK64apG0PSVB2D0SMK_s42 td1_coco_V6c1fK64apG0PSLT10W15VB2D0_N44_s42 td1_nus_V6fK64apG0PSVB2D0_N9_s42 td1_flickr_V6fK64apG0PSVB2D0_N9_s42; do
    echo "python $S/train_stub.py --tag $t" > "$O/cmds/$t.cmd"; done
  for f in stageRA/postbio_score.py stageRA/codon_distance_sharing.py stageRA/collision_decomp.py stageV7/u2_usage.py; do
    cat > "$TD/$f" <<'PY'
import os, sys, json
for flag in ("--out", "--dist_out"):
    if flag in sys.argv:
        p = sys.argv[sys.argv.index(flag) + 1]; os.makedirs(os.path.dirname(p), exist_ok=True); json.dump({}, open(p, "w"))
sys.exit(1 if os.environ.get("STUB_FAIL") == "score" else 0)
PY
  done
  cat > "$O/check_vb2d0.py" <<PY
import os, sys, json
a = sys.argv[1]
f = os.environ.get("STUB_FAIL", "")
if a == "--resolve-smoke-ok":
    if f == "resolve":
        sys.exit(1)
    p = os.path.join(os.environ["BB_OUT_ROOT"], "VB2D0_smoke", "smoke_ok.json")
    if not os.path.isfile(p):
        sys.exit(1)
    print(p); sys.exit(0)
if a == "--check-smoke":
    if f == "check":
        sys.exit(1)
    json.dump({"guards_s": {"coco_T10W15": 3600, "nus_base": 3600, "flickr25k_base": 3600}}, open(os.path.join(os.environ["BB_OUT_ROOT"], "VB2D0_smoke", "smoke_ok.json"), "w"))
    sys.exit(0)
sys.exit(1 if f == "check" else 0)
PY
  sed -e "s|^TD=[^;]*;|TD=$TD;|" -e "s|R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense;|R=$S/res; C=$S/cache;|" \
      -e "s|^REPLY=[^;]*;|REPLY=$S/reply.txt;|" -e "s|^ST=[^;]*;|ST=$S/st;|" "$REAL" > "$O/run_vb2d0.sh"
  diff <(sed -e '/^TD=/d' -e '/^PYB=/d' -e '/^REPLY=/d' -e '/^ST=/d' "$REAL") <(sed -e '/^TD=/d' -e '/^PYB=/d' -e '/^REPLY=/d' -e '/^ST=/d' "$O/run_vb2d0.sh") > /dev/null \
    || { echo "copy differs beyond TD= / R=,C= / REPLY= / ST="; exit 2; }
  ( cd $O && sha256sum check_vb2d0.py cmds/*.cmd > PINS_BB_VB2D0.txt )
}
expect() { if [ "$3" = "$2" ]; then echo "PASS $1 rc=$3"; else echo "FAIL $1 rc=$3 want=$2"; fail=1; fi; }
cells0() { local n; n=$(ls -d $S/res/*VB2D0_N* 2>/dev/null | wc -l); [ "$n" = "$2" ] && echo "PASS $1_cells=$n" || { echo "FAIL $1_cells=$n want=$2"; fail=1; }; }
r() { env PATH="$S/bin:$PATH" "$@" > "$S/log" 2>&1; }
setup; r bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_normal 0 $?
setup; echo x >> $O/check_vb2d0.py; r bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_pins 1 $?
setup; mkdir -p $O/out/VB2D0_smoke; r bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_out_exists 1 $?
setup; r env STUB_GPU=busy bash $O/run_vb2d0.sh smoke VB2D0 1; expect smoke_gpu_busy 1 $?
setup; r env STUB_GPU=fail bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_gpu_query_fail 1 $?
setup; r env STUB_FAIL=cell bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_cell_fail 1 $?
setup; r env STUB_FAIL=check bash $O/run_vb2d0.sh smoke VB2D0 0; expect smoke_check_fail 1 $?
setup; r bash $O/run_vb2d0.sh smoke VB2 0; expect wrong_arm 2 $?
ready() { setup; r bash $O/run_vb2d0.sh smoke VB2D0 0; }
ready; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_normal 0 $?; cells0 cells_normal 3
ready; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 1"; expect cells_duplicate_gpu 2 $?; cells0 cells_duplicate_gpu 0
ready; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 7"; expect cells_not_a_gpu_index 2 $?; cells0 cells_not_a_gpu_index 0
ready; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 x"; expect cells_non_integer_gpu 2 $?; cells0 cells_non_integer_gpu 0
ready; r bash $O/run_vb2d0.sh cells VB2D0 "0 1"; expect cells_two_gpus 2 $?; cells0 cells_two_gpus 0
ready; r env STUB_FAIL=resolve bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_resolve_refused 1 $?; cells0 cells_resolve_refused 0
setup; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_without_smoke 1 $?; cells0 cells_without_smoke 0
ready; r env STUB_GPU=busy bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_gpu_busy 1 $?; cells0 cells_gpu_busy 0
ready; mkdir -p $O/out/VB2D0; r bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_out_exists 1 $?; cells0 cells_out_exists 0
ready; r env STUB_FAIL=cell_nus bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_one_cell_fails 1 $?
ready; r env STUB_FAIL=score bash $O/run_vb2d0.sh cells VB2D0 "0 1 2"; expect cells_scoring_fails 1 $?
rm -rf "$S"
exit $fail
