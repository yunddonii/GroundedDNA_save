"""(2026-11-29, T2CT T2 cells) mutation check of make_t2ct_t2_pins.sh against tests/test_t2ct_t2_pins.py. Copies ONLY those two files into
WORKDIR (WORKDIR/make_t2ct_t2_pins.sh, WORKDIR/tests/test_t2ct_t2_pins.py; the tests build their own synthetic tree), basetemp outside
WORKDIR and removed after each run. DETECTED = pytest rc != 0 with 'N failed' and no 'error'. Run 1 of this list (6/7; the overwrite
mutant undetected) was made with the same list as an inline script: mutants_t2_pin_builder_20261129.txt. Usage: WORKDIR OUT_TXT"""
import hashlib
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
W, OUT = sys.argv[1], sys.argv[2]
if os.path.exists(W) or os.path.exists(W + "_pt") or os.path.exists(OUT):
    sys.exit("WORKDIR, its basetemp or OUT exists")
os.makedirs(os.path.join(W, "tests"))
shutil.copy(os.path.join(SRC, "make_t2ct_t2_pins.sh"), W)
shutil.copy(os.path.join(SRC, "tests", "test_t2ct_t2_pins.py"), os.path.join(W, "tests"))
B = os.path.join(W, "make_t2ct_t2_pins.sh")
base = open(B).read()
M = [("content verify removed", 'sha256sum -c --quiet "$P.tmp" || { echo "the new PIN list does not verify; not issued"; exit 1; }\n', ""),
     ("exclusive link replaced by an overwrite", 'ln -- "$P.tmp" "$P" || {', 'cp -- "$P.tmp" "$P" || {'),
     ("CUR-B PIN verify removed", '  ( cd $T && sha256sum -c --quiet PINS_T2CT_CURB.txt ) || { echo "the CUR-B PIN no longer verifies"; exit 1; }\n', ""),
     ("manifest arm not checked", "assert m['version'] == 1 and m['complete'] is True and m['arm'] == sys.argv[1] and len(m['entries']) == 9\n",
      "assert m['version'] == 1 and m['complete'] is True and len(m['entries']) == 9\n"),
     ("CUR-B evidence listed for CPDT2 too", 'if [ "$ARM" = CURT2 ]; then\n', "if true; then\n"),
     ("gate-1 PIN verify removed", '( cd $T && sha256sum -c --quiet PINS_T2CT_GATE1.txt ) || { echo "the gate-1 PIN no longer verifies"; exit 1; }\n', ""),
     ("arm usage check removed", 'case "$ARM" in CURT2|CPDT2) ;; *) echo "usage: make_t2ct_t2_pins.sh CURT2|CPDT2"; exit 2 ;; esac\n', "")]


def run():
    bt = W + "_pt"
    r = subprocess.run(["/home/yschoi/.conda/envs/dna_hashing/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", bt,
                        "tests/test_t2ct_t2_pins.py"], cwd=W, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    shutil.rmtree(bt, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, t[-1] if t else ""


rc0, t0 = run()
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()   # noqa: E731
lines = [f"builder {sh(B)} test {sh(os.path.join(W, 'tests', 'test_t2ct_t2_pins.py'))}", f"baseline rc={rc0} :: {t0}"]
assert rc0 == 0 and "failed" not in t0, t0
det = 0
for name, old, new in M:
    assert base.count(old) == 1, name
    open(B, "w").write(base.replace(old, new))
    rc, t = run()
    open(B, "w").write(base)
    d = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    det += d
    lines.append(f"{name:45s} rc={rc} detected={d} :: {t}")
lines.append(f"DETECTED {det}/{len(M)}")
open(OUT, "x").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if det == len(M) else 1)
