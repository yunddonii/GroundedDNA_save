"""(2026-11-29, supervision 0d CURB-GPU-QUERY-TIMEOUT-EVIDENCE) supplementary mutant check, independent of battery run 2. Copies stageT2CT
(no out / pre_* / PINS_* / __pycache__) to WORKDIR; runs tests/test_t2ct_curb_supp_gpu.py on the unchanged copy (must be 2 passed); then with
ONLY the compute-apps query's 'timeout 60 ' removed from run_t2ct_curb.sh (exactly one replacement) the forced-timeout test must fail on its
designated assertion ('AssertionError: TRACE: the compute-apps query was not called') -- a collection / environment error or a pytest
timeout is NOT a detection. basetemp outside the copy, removed after each run; free space >= 40 / 30 GiB; records the tested sha256.
v2 (2026-11-29 20:5x): v1 required EXACTLY '1 failed'. Its run (supp_gpu_curb_20261129.json, tmux t2ct_curb_supp_gpu_20261129, rc 1) showed
that the positive control ALSO fails under this mutant, because it too asserts that the compute-apps query ran under 'timeout 60'. That
was a wrong declaration in v1 (the v1 record and tool are kept: pre_0d_review/run_curb_supp_gpu_v1_*.py). v2 declares, from that observed
output, the expected failure set = {the forced-timeout test, the positive control}: detected iff rc 1, no pytest timeout, tail '2 failed'
without 'error', the FAILED set equals exactly those two tests, and the designated assertion message is in the output.
Usage: run_curb_supp_gpu.py WORKDIR OUT_JSON"""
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
OLD = "apps=$(timeout 60 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
NEW = "apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
TEST = "tests/test_t2ct_curb_supp_gpu.py"
WANT_FAIL = {"FAILED tests/test_t2ct_curb_supp_gpu.py::test_compute_apps_query_timeout_is_refused",
             "FAILED tests/test_t2ct_curb_supp_gpu.py::test_compute_apps_query_under_the_fake_timeout_passes"}
WANT_MSG = "AssertionError: TRACE: the compute-apps query was not called under 'timeout 60'"
BT = WORK.rstrip("/") + "_pt"
if os.path.exists(WORK) or os.path.exists(BT) or os.path.exists(OUT):
    sys.exit("work dir, its basetemp or the output exists")
st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if st.f_bavail * st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*", "pre_*", "PINS_*"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
FILES = ("run_t2ct_curb.sh", "check_t2ct_gnest.py", "tests/test_t2ct_curb.py", TEST)
tested = {f: sha(os.path.join(WORK, f)) for f in FILES}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in FILES), "the copy differs from the source"
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def run():
    st = os.statvfs(WORK)
    if st.f_bavail * st.f_frsize / 2 ** 30 < 30:
        sys.exit("free space < 30 GiB; stopping")
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider", "--basetemp", BT, TEST],
                           cwd=WORK, env=env, capture_output=True, text=True, timeout=1800)
        full, rc, timed_out = r.stdout + r.stderr, r.returncode, False
    except subprocess.TimeoutExpired as ex:
        full, rc, timed_out = (ex.stdout or "") if isinstance(ex.stdout, str) else "", None, True
    shutil.rmtree(BT, ignore_errors=True)
    t = full.strip().splitlines()
    return {"rc": rc, "timed_out": timed_out, "tail": t[-1] if t else "", "failed": [ln for ln in t if ln.startswith(("FAILED", "ERROR"))],
            "designated_assertion_seen": WANT_MSG in full}


b = run()
ok0 = b["rc"] == 0 and not b["timed_out"] and "2 passed" in b["tail"] and "failed" not in b["tail"] and "error" not in b["tail"]
p = os.path.join(WORK, "run_t2ct_curb.sh")
base = open(p).read()
n = base.count(OLD)
assert n == 1, n
open(p, "w").write(base.replace(OLD, NEW))
mutated_sha = sha(p)
m = run()
open(p, "w").write(base)
assert sha(p) == tested["run_t2ct_curb.sh"], "restore failed"
det = (m["rc"] == 1 and not m["timed_out"] and bool(re.match(r"2 failed in ", m["tail"])) and "error" not in m["tail"]
       and {x.split(" - ")[0] for x in m["failed"]} == WANT_FAIL and m["designated_assertion_seen"])
rec = {"tested_sha256": tested, "baseline": b, "mutant": {"name": "compute-apps query without timeout (run_t2ct_curb.sh, 1 replacement)",
       "replacements": n, "mutated_runner_sha256": mutated_sha, **m, "detected": det}, "pass": ok0 and det}
json.dump(rec, open(OUT, "x"), indent=1)
print(json.dumps(rec, indent=1))
sys.exit(0 if rec["pass"] else 1)
