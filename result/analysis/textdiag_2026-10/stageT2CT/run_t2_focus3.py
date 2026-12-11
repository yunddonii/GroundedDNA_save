"""(2026-11-30, supervision groundeddna-25) focused check on the FINAL test file: the normal baseline (the whole tests/test_t2ct_t2.py, no
-k) and exactly the three mutants battery run 1 did not detect ('base tag check off', 'ambiguous entry read further', 'changed-base entry
read further'). The three mutant definitions (file, old, new, -k) are READ from run_t2_mutants.py (8f5a0038) by parsing its M list, not
retyped. Same rules as that driver: a COPY of stageT2CT, basetemp OUTSIDE the copy (removed after each run), >= 40 GiB free to start,
-x for the mutants; DETECTED = rc != 0, 'N failed' in the last line, no 'error'. Additionally records, per mutant, the FAILED test ids and
the assertion lines pytest prints (-rf, short tracebacks). Usage: run_t2_focus3.py WORKDIR OUT_JSON"""
import ast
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
NAMES = ["base tag check off", "ambiguous entry read further", "changed-base entry read further"]
TEST = "tests/test_t2ct_t2.py"
if os.path.exists(WORK) or os.path.exists(WORK.rstrip("/") + "_pt") or os.path.exists(OUT):
    sys.exit("WORKDIR, its basetemp or OUT exists")
_st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if _st.f_bavail * _st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")

drv = open(os.path.join(SRC, "run_t2_mutants.py")).read()
tree = ast.parse(drv)
node = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "M"][0]
consts = {}
for n in tree.body:                                                   # RUN / CHK / TEST / KR / KC string constants of the driver
    if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Constant, ast.Tuple)):
        try:
            v = ast.literal_eval(n.value)
        except ValueError:
            continue
        for t, x in zip(n.targets[0].elts if isinstance(n.targets[0], ast.Tuple) else [n.targets[0]],
                        v if isinstance(n.targets[0], ast.Tuple) else [v]):
            consts[t.id] = x
M = eval(compile(ast.Expression(node.value), "M", "eval"), {"__builtins__": {}}, consts)
pick = [m for m in M if m[0] in NAMES]
assert [m[0] for m in pick] == NAMES, [m[0] for m in pick]

shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*", "pre_*", "PINS_*"))
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
BT = WORK.rstrip("/") + "_pt"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(k, stop_first):
    cmd = [PY, "-m", "pytest", "-q", "-rf", "--tb=short", "-p", "no:cacheprovider", "--basetemp", BT] + (["-x"] if stop_first else []) + \
          (["-k", k] if k else []) + [TEST]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=3600)
    shutil.rmtree(BT, ignore_errors=True)
    txt = (r.stdout + r.stderr).strip()
    lines = txt.splitlines()
    return r.returncode, (lines[-1] if lines else ""), lines


files = ("run_t2ct_t2.sh", "check_t2ct_t2.py", TEST, "run_t2_mutants.py", "run_t2_focus3.py")
tested = {f: sha(os.path.join(WORK, f)) for f in files}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in tested), "the copy differs from the source"
rc0, t0, _ = run("", False)
res = {"purpose": "focused check of the 3 run-1 survivors on the final test file + normal baseline", "tested_sha256": tested,
       "driver_mutant_names": NAMES, "baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0 and "error" not in t0, ("baseline must pass", t0)
base = {}
for name, f, old, new, k in pick:
    base.setdefault(f, open(os.path.join(WORK, f)).read())
    assert base[f].count(old) == 1, (name, base[f].count(old))
    open(os.path.join(WORK, f), "w").write(base[f].replace(old, new))
    rc, t, lines = run(k, True)
    open(os.path.join(WORK, f), "w").write(base[f])
    assert sha(os.path.join(WORK, f)) == tested[f], "restore failed"
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "k": k, "old": old, "new": new, "rc": rc, "tail": t, "detected": det,
                           "failed_tests": [ln for ln in lines if ln.startswith("FAILED ")],
                           "assertion_lines": [ln.strip() for ln in lines if ln.lstrip().startswith("E ")][:12]})
    print(f"{name:40s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "x"), indent=1)
print(f"baseline rc={rc0} :: {t0}")
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
