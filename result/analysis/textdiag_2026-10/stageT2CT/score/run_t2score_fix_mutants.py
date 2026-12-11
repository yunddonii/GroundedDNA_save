"""(2026-11-30, supervision 68 review) focused mutation check of the three fixed paths only (T2S-TABLE-ARMS / T2S-REPORT-FAMILY,
T2S-APPLIED-SHA, T2S-REPORT-OWNOTHER) against tests/test_t2score.py, in a COPY of stageT2CT/score; same detection rule as
run_t2score_mutants.py (rc != 0, 'N failed', no 'error'); basetemp outside the copy. The earlier run 1 (22/25) and run 2 (27/27) records are
not repeated. Usage: run_t2score_fix_mutants.py WORKDIR OUT_JSON"""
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
TB, PB = "t2_table.py", "make_t2score_pins.py"
M = [
    ("table: CI rows read TC / BASE again", TB,
     '        rows["A"][ax] = [ci_row(S[s], s, f"A/{ax}/ap", lambda m, s=s, ax=ax: S[s]["models"][m]["A"][ax]["ap"], t2, base) for s in SEEDS]',
     '        rows["A"][ax] = [TT.ci_row(S[s], s, f"A/{ax}/ap", lambda m, s=s, ax=ax: S[s]["models"][m]["A"][ax]["ap"]) for s in SEEDS]'),
    ("table: renderer reads TC / BASE again", TB, '        L.append(f"| {ax} | " + " | ".join(ci_cell(x, t2, base) for x in rr)',
     '        L.append(f"| {ax} | " + " | ".join(TT.ci_cell(x) for x in rr)'),
    ("table: header names fixed TC / BASE", TB, 'f"| axis | s42 {t2} / {base} / Δ [lo, hi] (n) | s43 | s44 | 3-seed |"', '"| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |"'),
    ("table: verify collects every file", TB, '    for name in expected_verify(ds, ep, t2, base, ctrl):',
     '    for name in [f[:-len("_verify.json")] for f in sorted(os.listdir(verify_dir)) if f.endswith("_verify.json")]:'),
    ("table: CTRL never expected", TB, '    if ctrl and ep == PRIMARY[ds]:\n', '    if False:\n'),
    ("table: missing expected record tolerated", TB, '        if not os.path.isfile(p):\n            raise TT.TableError(f"expected verify record missing: {name}")',
     '        if not os.path.isfile(p):\n            continue'),
    ("own-other: global slot 0 in other", TB, 'for j in (1, 2, 3, 4) if j != m]).mean(0)', 'for j in (0, 1, 2, 3, 4) if j != m]).mean(0)'),
    ("own-other: undefined queries kept", TB, '                return [None if not np.isfinite(x) else float(x) for x in own - oth]',
     '                return [float(np.nan_to_num(x)) for x in own - oth]'),
    ("pins: approved sha not compared", PB, '        elif rp in amap and now[p] != amap[rp]:\n', '        elif False:\n'),
    ("pins: unapproved change allowed", PB, '        if p in changed and rp not in amap:\n', '        if False:\n'),
    ("pins: POST_APPLY bytes not checked", PB, '    if sha(APPLIED) != APPLIED_SHA:\n', '    if False:\n'),
]
if os.path.exists(WORK) or os.path.exists(WORK.rstrip("/") + "_pt") or os.path.exists(OUT):
    sys.exit("WORKDIR, its basetemp or OUT exists")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "PINS_*", "pre_*"))
files = sorted({m[1] for m in M})
base = {f: open(os.path.join(WORK, f)).read() for f in files}
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8",
       "T2SCORE_DIR": WORK}
BT = WORK.rstrip("/") + "_pt"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731


def run(stop_first):
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT] + (["-x"] if stop_first else []) + ["tests/test_t2score.py"]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=1800)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


tested = {f: sha(os.path.join(WORK, f)) for f in files + ["tests/test_t2score.py"]}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in tested), "the copy differs from the source"
for name, f, old, new in M:
    assert base[f].count(old) == 1, (name, base[f].count(old))
rc0, t0 = run(False)
res = {"tested_sha256": tested, "baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0 and "error" not in t0, ("baseline must pass", t0)
for name, f, old, new in M:
    open(os.path.join(WORK, f), "w").write(base[f].replace(old, new))
    rc, t = run(True)
    open(os.path.join(WORK, f), "w").write(base[f])
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "rc": rc, "tail": t, "detected": det})
    print(f"{name:45s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "x"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
