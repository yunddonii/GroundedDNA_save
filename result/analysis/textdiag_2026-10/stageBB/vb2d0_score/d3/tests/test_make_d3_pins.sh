#!/usr/bin/env bash
# Synthetic check of make_vb2d0_d3_pins.sh (supervision 9947109a D2): temporary D / S trees only (no real checkpoint). Cases:
#   normal (9 rows) -> rc 0, PIN written, no leftover .rows / .paths / .tmp;  last row's record wrong (rows 1-8 succeed first) -> rc != 0,
#   no PIN, no leftovers;  first row wrong -> the same;  8 rows -> rc != 0 (27 paths required), no PIN;
#   positive control: the DRAFT builder (draft0_preserved) on the last-row-wrong tree writes a PIN anyway (the defect being fixed).
# Usage: test_make_d3_pins.sh <scratch>      exit 0 iff every case behaves as stated
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); NEW=$HERE/make_vb2d0_d3_pins.sh; OLD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/draft0_preserved/make_vb2d0_d3_pins.sh
X=${1:?scratch}; fail=0
mk() {   # mk <case dir> <nrows> <bad row index or -1>
  local c=$1 n=$2 bad=$3; rm -rf $c; mkdir -p $c/S/out_d3_s42 $c/D/tests $c/runs
  for f in tool.py ident.py; do echo "$f" > $c/S/$f; done
  ( cd $c/S && sha256sum $c/S/tool.py $c/S/ident.py > PINS_D3.txt ); echo '{}' > $c/S/out_d3_s42/D3_shift.json
  for f in vb2d0_d3.py vb2d0_d3_manifest.py run_vb2d0_d3.sh make_vb2d0_d3_pins.sh tests/test_vb2d0_d3.py tests/test_make_d3_pins.sh; do echo x > $c/D/$f; done
  /home/yschoi/.conda/envs/dna_hashing/bin/python - "$c" "$n" "$bad" <<'PY'
import hashlib, json, os, sys
c, n, bad = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
for i in range(n):
    d = os.path.join(c, "runs", f"r{i}"); os.makedirs(d)
    ck = os.path.join(d, "model_state_dict.pth"); open(ck, "wb").write(f"ckpt {i}".encode())
    rt = ck + ".runtime.json"; open(rt, "w").write("{}"); ap = os.path.join(d, "args.txt"); open(ap, "w").write("a--1\n")
    h = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    rows.append({"ckpt_path": ck, "ckpt_sha256_record": "0" * 64 if i == bad else h, "runtime_path": rt, "args_path": ap})
json.dump({"schema": "d3_manifest/1", "rows": rows}, open(os.path.join(c, "D", "vb2d0_d3_manifest.json"), "w"))
PY
}
run() { env VB2D0_D3_DIR=$1/D D3_SRC_DIR=$1/S bash $2 > $1/log 2>&1; }
left() { ls $1/D/PINS_VB2D0_D3.txt.* 2>/dev/null | wc -l; }
expect() { if [ "$2" = "$3" ]; then echo "PASS $1 ($3)"; else echo "FAIL $1 got '$3' want '$2'"; fail=1; fi; }
mk $X/normal 9 -1; run $X/normal $NEW; rc=$?
expect normal_rc 0 $rc; expect normal_pin yes $([ -f $X/normal/D/PINS_VB2D0_D3.txt ] && echo yes || echo no)
expect normal_rows 27 $(grep -c "/runs/r" $X/normal/D/PINS_VB2D0_D3.txt); expect normal_leftovers 0 $(left $X/normal)
mk $X/last_bad 9 8; run $X/last_bad $NEW; rc=$?
expect last_bad_refused yes $([ $rc -ne 0 ] && echo yes || echo no); expect last_bad_no_pin no $([ -f $X/last_bad/D/PINS_VB2D0_D3.txt ] && echo yes || echo no)
expect last_bad_leftovers 0 $(left $X/last_bad); expect last_bad_message yes $(grep -q "row producer failed" $X/last_bad/log && echo yes || echo no)
expect last_bad_stopped_at_the_producer no $(grep -q "row list has" $X/last_bad/log && echo yes || echo no)
expect last_bad_no_later_step_ran no $(grep -q "No such file" $X/last_bad/log && echo yes || echo no)   # (run-2 D16) exit at the producer check itself
mk $X/first_bad 9 0; run $X/first_bad $NEW; rc=$?
expect first_bad_refused yes $([ $rc -ne 0 ] && echo yes || echo no); expect first_bad_no_pin no $([ -f $X/first_bad/D/PINS_VB2D0_D3.txt ] && echo yes || echo no)
mk $X/eight 8 -1; run $X/eight $NEW; rc=$?
expect eight_refused yes $([ $rc -ne 0 ] && echo yes || echo no); expect eight_no_pin no $([ -f $X/eight/D/PINS_VB2D0_D3.txt ] && echo yes || echo no)
# positive control: the draft builder, with only its two directory lines pointed at the temporary tree
mk $X/draft 9 8
sed -e "s|^D=/home/yschoi/[^;]*; P=|D=$X/draft/D; P=|" -e "s|^S=/home/yschoi/.*diag3/d3$|S=$X/draft/S|" $OLD > $X/draft/old_builder.sh
grep -q "^D=$X/draft/D; P=" $X/draft/old_builder.sh && grep -q "^S=$X/draft/S$" $X/draft/old_builder.sh || { echo "FAIL draft copy not redirected"; fail=1; }
bash $X/draft/old_builder.sh > $X/draft/log 2>&1; rc=$?
expect draft_defect_reproduced yes $([ -f $X/draft/D/PINS_VB2D0_D3.txt ] && echo yes || echo no)
rm -rf $X; exit $fail
