"""(2026-11-29, T2CT gate 1) supplementary mutation battery. (a) the WHOLE seed condition of check_t2ct.check_args (run2's
'seed re-allowed' mutant disabled only one of two independent guards -- IGNORE and the value check -- so it was weak, not a gap);
(b) the local tmux wrapper v2 (supervision 68 G1-LOCAL-CMD-WRITE); (c) the extraction rc guard (run2 left it undetected because the
output-presence check also stops a failed extraction that writes nothing; a new test covers rc != 0 with outputs present). Same rules as run_gate1_mutants.py: a COPY, basetemp OUTSIDE the
copy and removed after every run, free-space floors, DETECTED = rc != 0 + 'N failed' + no collection error.
Usage: run_gate1_mutants_supp.py WORKDIR OUT_JSON"""
import json
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WORK, OUT = sys.argv[1], sys.argv[2]
BT = WORK.rstrip("/") + "_pt"
M = [
    ("whole seed condition off (IGNORE + value check)", "check_t2ct.py", "tests/test_t2ct_gate1.py",
     [('IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag", "stop_after_epoch"}\n',
       'IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag", "stop_after_epoch", "random_seed", "val_split_seed"}\n'),
      ('        ok[f"{k} = {v} and = the reference"] = k in a and k in r and value(a[k], k) == v and value(r[k], k) == v\n',
       '        ok[f"{k} = {v} and = the reference"] = True\n')]),
    ("runner ignores extraction rc (run2 gap, new test)", "run_t2ct_gate1.sh", "tests/test_t2ct_gate1.py",
     [('    > $OUT/gmech_sr_e004.log 2>&1 || { echo "[t2ct-g1] SR extraction failed"; exit 16; }\n', '    > $OUT/gmech_sr_e004.log 2>&1\n')]),
    ("whole extraction guard off (rc + outputs present)", "run_t2ct_gate1.sh", "tests/test_t2ct_gate1.py",
     [('    > $OUT/gmech_sr_e004.log 2>&1 || { echo "[t2ct-g1] SR extraction failed"; exit 16; }\n', '    > $OUT/gmech_sr_e004.log 2>&1\n'),
      ('[ -s $OUT/gmech_sr_raw_dump.npy ] && [ -s $OUT/gmech_sr_e004.npz ] || { echo "[t2ct-g1] SR extraction left no npz / dump"; exit 16; }\n', '')]),
    ("wrapper: command-file verification off", "tmux_local_run.sh", "tests/test_tmux_local_run.py",
     [('[ "$GOT" = "$CONTENT" ] || { echo "command file verification failed (empty or partial write)"; cleanup; exit 3; }\n', ''),
      ('[ "$GOT" = "$CONTENT" ] || { echo "final command file differs from the intended bytes"; exit 3; }\n', '')]),
    ("wrapper: existing-record check off", "tmux_local_run.sh", "tests/test_tmux_local_run.py",
     [('for x in cmd log status; do [ -e "$SD/$NAME.$x" ] && { echo "$SD/$NAME.$x exists"; exit 4; }; done\n', '')]),
    ("wrapper: STARTED even when tmux fails", "tmux_local_run.sh", "tests/test_tmux_local_run.py",
     [('  || { echo "tmux new-session failed (command file kept: $SD/$NAME.cmd)"; exit 5; }\n', '  || true\n')]),
]


def free_gib(p):
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize / 2 ** 30


if os.path.exists(WORK) or os.path.exists(BT):
    sys.exit(f"{WORK} or its basetemp exists")
if free_gib(os.path.dirname(WORK.rstrip("/"))) < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "suite_*"))
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}


def run(test):
    if free_gib(WORK) < 30:
        sys.exit("free space < 30 GiB; stopping")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT, test], cwd=WORK, env=env,
                       capture_output=True, text=True, timeout=1800)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


res = {"baseline": {}, "mutants": []}
for test in sorted({m[2] for m in M}):
    rc0, t0 = run(test)
    res["baseline"][test] = {"rc": rc0, "tail": t0}
    assert rc0 == 0 and "failed" not in t0, ("baseline must pass", test, t0)
for name, f, test, reps in M:
    base = open(os.path.join(WORK, f)).read()
    txt = base
    for old, new in reps:
        assert txt.count(old) == 1, (name, old[:60], txt.count(old))
        txt = txt.replace(old, new)
    open(os.path.join(WORK, f), "w").write(txt)
    rc, t = run(test)
    open(os.path.join(WORK, f), "w").write(base)
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "test": test, "rc": rc, "tail": t, "detected": det})
    print(f"{name:52s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "w"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
