"""Mutation battery for check_tcrt.py / gen_tcrt.py: each mutant disables one whole condition in a COPY of the tcrt folder under a scratch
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
CK, GN, TE, SG = "check_tcrt.py", "gen_tcrt.py", "tau_evidence.py", "smoke_gate.py"
MUTANTS = [
    ("M01", CK, "runner rc", '    ok[f"{tag} runner rc 0"] = rc.get(tag) == 0\n', '    ok[f"{tag} runner rc 0"] = True\n'),
    ("M02", CK, "one run dir / worktree", '= len(main) == 1 and not wt\n', '= len(main) >= 1\n'),
    ("M03", CK, "route line", '    ok[f"{tag} cell log names the round-7 route"] = ROUTE_LINE in txt\n', '    ok[f"{tag} cell log names the round-7 route"] = True\n'),
    ("M04", CK, "traceback", '    ok[f"{tag} cell log has no Traceback"] = bool(txt) and "Traceback" not in txt\n', '    ok[f"{tag} cell log has no Traceback"] = True\n'),
    ("M05", CK, "missing reference key", '    ok[f"{tag} no 10-22 reference key missing"] = not missing\n', '    ok[f"{tag} no 10-22 reference key missing"] = True\n'),
    ("M06", CK, "shared key differs", '= not differ\n', '= True\n'),
    ("M07", CK, "explicit values", '        ok[f"{tag} args {k} = {v}"] = k in a and value(a[k], k) == v\n', '        ok[f"{tag} args {k} = {v}"] = True\n'),
    ("M08", CK, "epochs in order", '= [r_.get("epoch") for r_ in rows] == [str(e) for e in range(stop + 1)]\n', '= bool(rows)\n'),
    ("M09", CK, "finite train values", '    ok[f"{tag} every train_* value finite"] = bool(rows) and all(', '    ok[f"{tag} every train_* value finite"] = True or all('),
    ("M10", CK, "eval finite", '    ok[f"{tag} eval_mAP_at_R finite at epoch {stop}"] = bool(rows) and finite(rows[-1].get("eval_mAP_at_R"))\n', '    ok[f"{tag} eval_mAP_at_R finite at epoch {stop}"] = True\n'),
    ("M11", CK, "checkpoint sha from bytes", ' and rt.get("checkpoint_sha256") == sha(p)\n', '\n'),
    ("M12", CK, "checkpoint epoch", '            good = rt.get("checkpoint_epoch_zero_based") == want_ep and', '            good = True and'),
    ("M13", CK, "checkpoint exists", '        good = os.path.isfile(p) and os.path.isfile(rt_p)\n        if good:\n', '        good = True\n        if os.path.isfile(p) and os.path.isfile(rt_p):\n'),
    ("M14", CK, "smoke wall range", '    ok["smoke wall time recorded (10 .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600\n', '    ok["smoke wall time recorded (10 .. 3,600 s)"] = wall is not None\n'),
    ("M15", CK, "guard formula", "math.ceil(3 * 45 * wall", "math.ceil(1 * 45 * wall"),
    ("M16", CK, "smoke write once", '    if os.path.exists(out):\n        print(f"{out} exists; refusing")\n        return 2\n    tag = G.smoke_tag()', '    if False:\n        return 2\n    tag = G.smoke_tag()'),
    ("M17", CK, "cells same key set", '    ok[f"s{seed} B26 and TC26 carry the same args keys"] = set(A) == set(C)\n', '    ok[f"s{seed} B26 and TC26 carry the same args keys"] = True\n'),
    ("M18", CK, "cells arm diff", '= set(diff) <= IGNORE | {FLAGKEY} and FLAGKEY in diff\n', '= True\n'),
    ("M19", CK, "cells missing arm", '            ok[f"s{seed} both arms have a run dir"] = False\n', '            pass\n'),
    ("M20", GN, "gen TC = B26 + flag", '] = tt == b + FLAG\n', '] = True\n'),
    ("M21", GN, "gen frozen source sha", '    assert sha(p) == SRC_SHA[seed], f"frozen base command changed: {p}"\n', '    pass\n'),
    ("M22", GN, "gen file content", '        ok[f"{k}.cmd content = generator output"] = os.path.isfile(p) and open(p).read() == v + "\\n"\n', '        ok[f"{k}.cmd content = generator output"] = True\n'),
    ("M23", CK, "flag key allowed for B26", 'FLAGKEY: "centered" if arm == "TC26" else "raw"}', 'FLAGKEY: "centered"}'),
    ("M24", CK, "root vs last check_equal", '        same = os.path.isfile(root) and os.path.isfile(last) and bool(CS.check_equal(root, last))\n', '        same = True\n'),
    ("M25", CK, "smoke needs tau evidence pass", '"] = tj.get("pass") is True and \\\n', '"] = True or \\\n'),
    ("M26", CK, "tau record inside the smoke dir", '        os.path.dirname(os.path.abspath(str(tj.get("record", "")))) == os.path.abspath(logdir)\n', '        True\n'),
    ("M27", TE, "T1 trainer args", '        ok[f"T1 trainer args {k} = {v}"] = ta.get(k) == v\n', '        ok[f"T1 trainer args {k} = {v}"] = True\n'),
    ("M28", TE, "T1 alpha", '    ok["T1 trainer args cibhash_dynamic_tau_alpha = 0.3"] = isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and abs(float(alpha) - 0.3) < 1e-12\n', '    ok["T1 trainer args cibhash_dynamic_tau_alpha = 0.3"] = True\n'),
    ("M29", TE, "T2 centered present", '    ok["T2 first training forward returned a finite [B, 5, D] text_part_centered"] = good_c\n', '    ok["T2 first training forward returned a finite [B, 5, D] text_part_centered"] = True\n'),
    ("M30", TE, "T3 constant offset", '        ok["T3 centered = raw caption - one vector per slot (row deviation <= 1e-5)"] = dev <= 1e-5\n', '        ok["T3 centered = raw caption - one vector per slot (row deviation <= 1e-5)"] = True\n'),
    ("M31", TE, "T3 non-zero offset", '        ok["T3 the per-slot offset is non-zero for the four local slots"] = all(v > 0 for v in nz)\n', '        ok["T3 the per-slot offset is non-zero for the four local slots"] = True\n'),
    ("M32", TE, "T4 loss finite", '    ok["T4 loss_cibhash_ntxent present and finite"] = torch.is_tensor(v) and bool(torch.isfinite(v).all()) or \\\n', '    ok["T4 loss_cibhash_ntxent present and finite"] = True or \\\n'),
    ("M33", TE, "T2 slot count", 'and c.shape[1] == 5 and', 'and'),
    ("M34", TE, "CLI refuses existing out", '    if os.path.exists(argv[2]):\n        print(f"{argv[2]} exists; refusing")\n        return 2\n', '    if False:\n        return 2\n'),
    ("M35", SG, "G1 status rc=0", '    ok["G1 smoke tmux status rc=0"] = "rc=0" in st and not any(l.startswith("rc=") and l != "rc=0" for l in st)\n', '    ok["G1 smoke tmux status rc=0"] = True\n'),
    ("M36", SG, "G1 status second rc", ' and not any(l.startswith("rc=") and l != "rc=0" for l in st)\n', '\n'),
    ("M37", SG, "G1 tmux log", '    ok["G1 tmux log has \'[tcrt] smoke ok\' and TMUX_RUN_RC=0"] = any(', '    ok["G1 tmux log has \'[tcrt] smoke ok\' and TMUX_RUN_RC=0"] = True or any('),
    ("M38", SG, "G2 every check", '    ok["G2 smoke_ok.json every check True"] = bool(checks) and all(v is True for v in checks.values())\n', '    ok["G2 smoke_ok.json every check True"] = True\n'),
    ("M39", SG, "G2 guard range", '    ok["G2 guard_s int in [7200, 43200]"] = isinstance(g, int) and not isinstance(g, bool) and 7200 <= g <= 43200\n', '    ok["G2 guard_s int in [7200, 43200]"] = True\n'),
    ("M40", SG, "G2 tau pass", '    ok["G2 tau_evidence.json pass"] = os.path.isfile(te) and json.load(open(te)).get("pass") is True\n', '    ok["G2 tau_evidence.json pass"] = True\n'),
    ("M41", SG, "G3 CMD line", '"] = len(cmdline) == 1 and os.path.isfile(cmdf) and \\\n', '"] = True or \\\n'),
    ("M42", SG, "G4 v1 sha", '    v1ok = os.path.isfile(v1pins) and sha(v1pins) == v1sha\n', '    v1ok = os.path.isfile(v1pins)\n'),
    ("M43", SG, "G4 non-launcher unchanged", '"] = bool(keep) and not moved\n', '"] = True\n'),
    ("M44", SG, "G3 cmd pins", '"] = len(cmds) == 7 and all(b.get(p) == a[p] for p in cmds)\n', '"] = True\n'),
    ("M45", SG, "G4 current pins verify", '"] = all(os.path.isfile(p) and sha(p) == h for p, h in b.items())\n', '"] = True\n'),
    ("M46", SG, "G5 sidecars", ' and json.load(open(rt)).get("checkpoint_sha256") == sha(p)\n', '\n'),
    ("M47", SG, "launcher set too wide", 'LAUNCHER = re.compile(r"/(run_tcrt\\.sh|make_tcrt_pins\\.sh|run_tcrt_mutants\\.py|tests/[^/]+)$")', 'LAUNCHER = re.compile(r"/(run_tcrt\\.sh|make_tcrt_pins\\.sh|run_tcrt_mutants\\.py|tests/[^/]+|check_tcrt\\.py)$")'),
    ("M48", SG, "CLI write once", '    if os.path.exists(a.out):\n        print(f"{a.out} exists; refusing")\n        return 2\n', '    if False:\n        return 2\n'),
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
        print("[tcrt-mut] baseline failed:", last)
        return 2
    for mid, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[tcrt-mut] {mid} pattern count {n}")
            continue
        rc, failed, last = run_copy(a.scratch, mid, (f, old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "file": f, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[tcrt-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[tcrt-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
