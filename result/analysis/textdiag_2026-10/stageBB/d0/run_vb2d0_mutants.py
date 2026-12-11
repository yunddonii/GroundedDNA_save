"""Mutation battery for check_vb2d0.py / gen_vb2d0.py (copy of stageSR/tcrt/run_tcrt_mutants.py): each mutant disables one whole condition in a COPY of the tcrt folder under a scratch
directory (the real folder is never modified). The unmutated copy must pass first. Detected = the copied suite fails with >= 1 FAILED test.
Usage: run_tcrt_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CK, GN = "check_vb2d0.py", "gen_vb2d0.py"
MUTANTS = [
    ("D01", GN, "gen pinned VB2 sha", '    assert sha(p) == pins[tag], f"{tag}: the VB2 command differs from PINS_BB_VB2"\n', '    pass\n'),
    ("D02", GN, "gen check VB2 + wd only", '] = g == base + EXTRA\n', '] = True\n'),
    ("D03", GN, "gen check file content", '        ok[f"{new_tag(s)}.cmd content = generator output"] = os.path.isfile(p) and open(p).read() == cmds[new_tag(s)] + "\\n"\n', '        ok[f"{new_tag(s)}.cmd content = generator output"] = True\n'),
    ("D04", CK, "ARMVAL weight_decay 0.0", 'CB.ARMVAL[ARM] = dict(CB.ARMVAL["VB2"], weight_decay="0.0")', 'CB.ARMVAL[ARM] = dict(CB.ARMVAL["VB2"])'),
    ("D05", CK, "group line wd 0", 'len(grp) == 1 and float(grp[0][3]) == 0.0,', 'len(grp) == 1,'),
    ("D06", CK, "per-epoch wd lines", "sorted(int(e) for e, _, _ in eps) == list(range(n_epochs)) and all(float(l) == 1e-5 and float(w) == 0.0 for _, l, w in eps),", "True,"),
    ("D07", CK, "no text suffix line", '"VB2D0: no [clip-text-suffix] line (no text suffix)": "[clip-text-suffix]" not in txt}', '"VB2D0: no [clip-text-suffix] line (no text suffix)": True}'),
    ("D08", CK, "csv epochs exact", '    if ep != [str(i) for i in range(n_epochs)]:\n', '    if False:\n'),
    ("D09", CK, "csv finite", '    if bad:\n        probs.append(f"non-finite or empty required cells in {bad[:5]}")\n', '    if False:\n        probs.append(f"non-finite or empty required cells in {bad[:5]}")\n'),
    ("D10", CK, "resolve status rc=0", '    if "rc=0" not in st or any(l.startswith("rc=") and l != "rc=0" for l in st):\n', '    if False:\n'),
    ("D11", CK, "resolve every check True", '        if not c or not all(v is True for v in c.values()):\n', '        if False:\n'),
    ("D12", CK, "resolve guards", "        if set(g) != set(CB.ROWS_OPT) or not all(isinstance(v, int) and not isinstance(v, bool) and 3600 <= v <= 43200 for v in g.values()):\n", "        if False:\n"),
    ("D13", CK, "resolve CMD line", '    if not (len(cmd) == 1 and os.path.isfile(smoke_cmd) and open(smoke_cmd).read() == cmd[0] + "\\n"):\n', '    if False:\n'),
    ("D14", CK, "resolve arm", '        if j.get("arm") != ARM:\n', '        if False:\n'),
    ("D15", CK, "resolve smoke_ok missing", '    if not os.path.isfile(p):\n        probs.append("no smoke_ok.json")\n', '    if False:\n        probs.append("no smoke_ok.json")\n'),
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
        print("[d0-mut] baseline failed:", last)
        return 2
    for mid, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[d0-mut] {mid} pattern count {n}")
            continue
        rc, failed, last = run_copy(a.scratch, mid, (f, old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "file": f, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[d0-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[d0-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
