"""Mutation battery for check_g1v16.py (2026-11-27; same harness as stageBB/d0/run_vb2d0_mutants.py): each mutant disables one whole
condition in a COPY of the g1v16 folder under a scratch directory (the real folder is never modified); detected = the copied pytest suite
fails with >= 1 FAILED / ERROR test. The unmutated copy must pass first.  Usage: run_g1v16_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CK = "check_g1v16.py"
F = "    if False:\n"
MUTANTS = [
    ("G01", "args: dataset segment", "    if sa is None or sb is None or sa != sb:\n", F),
    ("G02", "args: new keys = exactly the 3 D-b keys", "    if extra != sorted(DB_ARGS):\n", F),
    ("G03", "args: no reference key missing", "    if missing:\n", F),
    ("G04", "args: D-b keys at their defaults", "        if a.get(k) != v:\n", "        if False:\n"),
    ("G05", "args: shared keys equal", "        if k not in CB.LOC_KEYS and a[k] != b[k]:\n", "        if False:\n"),
    ("G06", "args: run-location keys", "    probs += pa + pb\n", "    pass\n"),
    ("G07", "vb2 arm = the fz rule", 'G15.NEW_KEYS["vb2"] = dict(G15.DB_KEYS)\n', 'G15.NEW_KEYS["vb2"] = dict(G15.NEW_KEYS["cpd"])\n'),
    ("G08", "pass needs literal True", '"pass": bool(ok) and all(v is True for v in ok.values()),', '"pass": True,'),
    ("G09", "the args part counts", "\"] = not pb\n", "\"] = True\n"),
    ("G10", "out written once", "    if os.path.exists(a.out):\n", F),
]


def run_copy(scratch, name, mutate):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__", "out", "mutants*.json"))
    if mutate:
        old, new = mutate
        p = os.path.join(d, CK)
        src = open(p).read()                    # (run-1 defect: open(p, "w") was evaluated before the read and emptied the file)
        assert src.count(old) == 1
        open(p, "w").write(src.replace(old, new))
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d, capture_output=True,
                       text=True, timeout=600, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", p.stdout, re.M)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(d, ignore_errors=True); shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, last


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--scratch", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing"); return 2
    os.makedirs(a.scratch, exist_ok=True)
    rc, _, last = run_copy(a.scratch, "baseline", None)
    res = {"baseline": {"rc": rc, "last": last}, "mutants": []}
    if rc != 0:
        json.dump(res, open(a.out, "x"), indent=1); print("[g16-mut] baseline failed:", last); return 2
    src = open(os.path.join(HERE, CK)).read()
    for mid, what, old, new in MUTANTS:
        n = src.count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"}); print(f"[g16-mut] {mid} pattern count {n}"); continue
        rc, failed, last = run_copy(a.scratch, mid, (old, new))
        broken = any("::" not in f for f in failed)      # a collection error (e.g. an empty or broken module) is not a detection
        det = rc != 0 and bool(failed) and not broken
        res["mutants"].append({"id": mid, "what": what, "detected": det, "broken": broken, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[g16-mut] {mid} {what}: {'DETECTED' if det else ('BROKEN' if broken else 'MISSED')} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app), "missed": [m["id"] for m in app if not m["detected"]],
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "x"), indent=1); print("[g16-mut] summary", res["summary"]); return 0


if __name__ == "__main__":
    sys.exit(main())
