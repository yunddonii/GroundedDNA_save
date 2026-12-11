"""Mutation battery for tcrtsr_check.py / tcrtsr_manifest.py / tcrtsr_table.py: each mutant disables one whole condition in a COPY of
the tcrtsr folder (scratch only; the real folder is never modified). The unmutated copy must pass first. Detected = the copied
suite fails with >= 1 FAILED test. Usage: run_tcrtsr_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CK, MN, TB = "tcrtsr_check.py", "tcrtsr_manifest.py", "tcrtsr_table.py"
MUTANTS = [
    ("R01", CK, "static runs entry_check", "        try:\n            bad += entry_check(e)\n", "        try:\n            pass\n"),
    ("R02", CK, "static PIN differs", "            elif pins[p] != e.get(sha_k):\n", "            elif False:\n"),
    ("R03", CK, "static not pinned", "            if p not in pins:\n                bad.append(f\"{path_k} not pinned\")\n            elif",
     "            if False:\n                bad.append(f\"{path_k} not pinned\")\n            elif p in pins and"),
    ("R04", CK, "static same path two shas", "            if p in seen and seen[p] != e.get(sha_k):\n", "            if False:\n"),
    ("R05", CK, "static CTRL reference pins", "                if pins.get(ref.get(path_k)) != ref.get(sha_k):\n", "                if False:\n"),
    ("R06", CK, "static duplicate names", "    if len(set(names)) != len(names):\n", "    if False:\n"),
    ("R07", CK, "static refuses when any entry bad", "            if bad:\n                print(f\"[tcrtsr-check] static:", "            if False:\n                print(f\"[tcrtsr-check] static:"),
    ("R08", CK, "entry checkpoint bytes", '    if sha(e["checkpoint"]) != e["checkpoint_sha256"]:\n', "    if False:\n"),
    ("R09", CK, "entry runtime epoch = entry epoch", '    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:\n', "    if False:\n"),
    ("R10", CK, "entry runtime sidecar changed", '    if sha(e["runtime"]) != e["runtime_sha256"]:\n', "    if False:\n"),
    ("R11", CK, "entry args/config", '        if sha(e[k]) != e[f"{k}_sha256"]:\n', "        if False:\n"),
    ("R12", CK, "entry output exists", '    if os.path.exists(e["out_npz"]):\n', "    if False:\n"),
    ("R13", CK, "entry unknown reference kind", '    elif ref.get("kind") != "new_run":\n', "    elif False:\n"),
    ("R14", CK, "entry epoch type", "    if not isinstance(ep, int) or isinstance(ep, bool) or ep < 0:\n", "    if False:\n"),
    ("R15", CK, "verify epoch equal", '        "epoch_equal": side.get("epoch") == ep,\n', '        "epoch_equal": True,\n'),
    ("R16", CK, "verify CTRL arrays", '        gate["ctrl_arrays_equal_attempt2"] = ok\n', '        gate["ctrl_arrays_equal_attempt2"] = True\n'),
    ("R17", CK, "manifest sha", "    if sha(path) != expected_sha:\n", "    if False:\n"),
    ("R18", CK, "pins file two shas", "            if p in d and d[p] != h:\n", "            if False:\n"),
    ("R19", MN, "manifest bytes vs runtime", '    if rt.get("checkpoint_sha256") != ck_sha:\n', "    if False:\n"),
    ("R20", MN, "manifest runtime epoch", '    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:\n', "    if False:\n"),
    ("R21", MN, "manifest one run dir", "    if len(m) != 1:\n", "    if False:\n"),
    ("R22", MN, "manifest sha from bytes", '"checkpoint_sha256": ck_sha,', '"checkpoint_sha256": rt.get("checkpoint_sha256"),'),
    ("R23", TB, "table header (no source-difference claim)", "2026-11-27 from the same current source", "2026-11-27 from different source snapshots (10-22 vs 10-28)"),
    ("R24", TB, "table write once", "    if os.path.exists(a.out):\n", "    if False:\n"),
    ("R25", TB, "table epoch role", 'role = "PRIMARY endpoint" if epoch == 44 else', 'role = "PRIMARY endpoint" if True else'),
]


def run_copy(scratch, name, mutate):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__", "out", "mutants*.json"))
    if mutate:
        f, old, new = mutate
        p = os.path.join(d, f)
        s = open(p).read()
        open(p, "w").write(s.replace(old, new))
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d,
                       capture_output=True, text=True, timeout=600, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = sorted(set(re.findall(r"^FAILED (\S+)", p.stdout, re.M)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, last


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.scratch, exist_ok=True)
    rc, _, last = run_copy(a.scratch, "baseline", None)
    res = {"baseline": {"rc": rc, "last": last}, "mutants": []}
    if rc != 0:
        json.dump(res, open(a.out, "w"), indent=1)
        print("[tcrtsr-mut] baseline failed:", last)
        return 2
    for mid, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[tcrtsr-mut] {mid} pattern count {n}")
            continue
        rc, failed, last = run_copy(a.scratch, mid, (f, old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "file": f, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[tcrtsr-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[tcrtsr-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
