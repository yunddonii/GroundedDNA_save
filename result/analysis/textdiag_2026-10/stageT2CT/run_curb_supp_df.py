"""(2026-11-29, supervision a2 CURB-DF-STATUS-TEST) supplementary mutant check, independent of battery run 2. Copies stageT2CT (no out /
pre_* / PINS_* / __pycache__) to WORKDIR, runs tests/test_t2ct_curb_supp_df.py on the unchanged copy (must pass), then with ONLY the
runner's df-status line removed (must end in an assertion failure: rc != 0, 'N failed', no 'error'). basetemp outside the copy, removed
after each run; free space >= 40 / 30 GiB. Records the sha256 of the tested files. Usage: run_curb_supp_df.py WORKDIR OUT_JSON"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WORK, OUT = sys.argv[1], sys.argv[2]
OLD = '  [ "$dfrc" -eq 0 ] || { echo "[t2ct-curb] df failed (rc $dfrc)"; return 1; }\n'
BT = WORK.rstrip("/") + "_pt"
if os.path.exists(WORK) or os.path.exists(BT) or os.path.exists(OUT):
    sys.exit("work dir, its basetemp or the output exists")
st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if st.f_bavail * st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*", "pre_*", "PINS_*"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
FILES = ("run_t2ct_curb.sh", "check_t2ct_gnest.py", "tests/test_t2ct_curb.py", "tests/test_t2ct_curb_supp_df.py")
tested = {f: sha(os.path.join(WORK, f)) for f in FILES}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in FILES), "the copy differs from the source"
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def run():
    st = os.statvfs(WORK)
    if st.f_bavail * st.f_frsize / 2 ** 30 < 30:
        sys.exit("free space < 30 GiB; stopping")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT, "tests/test_t2ct_curb_supp_df.py"],
                       cwd=WORK, env=env, capture_output=True, text=True, timeout=1800)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else ""), [ln for ln in t if ln.startswith(("FAILED", "ERROR"))]


rc0, t0, f0 = run()
rec = {"tested_sha256": tested, "baseline": {"rc": rc0, "tail": t0, "failed": f0}}
ok0 = rc0 == 0 and "2 passed" in t0 and "failed" not in t0 and "error" not in t0
p = os.path.join(WORK, "run_t2ct_curb.sh")
base = open(p).read()
assert base.count(OLD) == 1
open(p, "w").write(base.replace(OLD, ""))
rc1, t1, f1 = run()
open(p, "w").write(base)
det = rc1 != 0 and bool(re.search(r"\d+ failed", t1)) and "error" not in t1
rec["mutant"] = {"name": "df status ignored (run_t2ct_curb.sh line removed)", "rc": rc1, "tail": t1, "failed": f1, "detected": det}
rec["pass"] = ok0 and det
json.dump(rec, open(OUT, "x"), indent=1)
print(json.dumps(rec, indent=1))
sys.exit(0 if rec["pass"] else 1)
