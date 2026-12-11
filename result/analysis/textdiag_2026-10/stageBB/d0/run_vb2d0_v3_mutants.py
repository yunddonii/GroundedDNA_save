"""(v3: copy of run_vb2d0_v2_mutants.py for check_vb2d0_v3.py / run_vb2d0_v3.sh, + C62-C66)
Mutation battery for check_vb2d0_v2.py and run_vb2d0_v2.sh (2026-11-27; copy of run_vb2d0_mutants.py, extended to runner mutants).
Checker mutants: each disables one whole condition in a COPY of the d0 folder under a scratch directory (the real folder is never
modified); detected = the copied pytest suite fails with >= 1 FAILED/ERROR test. Runner mutants: a mutated COPY of the runner is given to
tests/fake_runner_check_v2.sh through FAKE_REAL; detected = the fake check exits non-zero. Both unmutated baselines must pass first.
Usage: run_vb2d0_v2_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CK = "check_vb2d0_v3.py"
F = "    if False:\n"
MUTANTS = [
    ("C01", "F1 arm missing", '        if k not in a:\n            probs.append(f"{k}: missing in', '        if False:\n            probs.append(f"{k}: missing in'),
    ("C02", "F1 arm value", "        elif a[k] != v:\n", "        elif False:\n"),
    ("C03", "F1 reference conflict", "            if b[k] != v:\n", "            if False:\n"),
    ("C04", "F1 fill", "            b[k] = v\n            filled.append(k)\n", "            filled.append(k)\n"),
    ("C05", "compare unrelated key", '        if va != vb:\n            probs.append(f"{k}: arm {va!r} vs CPD {vb!r}")\n', '        if False:\n            probs.append(f"{k}: arm {va!r} vs CPD {vb!r}")\n'),
    ("C06", "compare arm keys", "            if va != CB.ARMVAL[arm][k]:\n", "            if False:\n"),
    ("C07", "compare FIXED", '        if a.get(k) != v:\n            probs.append(f"{k}={a.get(k)!r}, expected {v!r}")\n', '        if False:\n            probs.append(f"{k}={a.get(k)!r}, expected {v!r}")\n'),
    ("C08", "restore args_ok", "    finally:\n        CB.args_ok = orig\n", "    finally:\n        pass\n"),
    ("C09", "rename args label", '    return {(f"{tag} {ARGS_LABEL}" if k == old else k): v for k, v in ok1.items()}\n', "    return dict(ok1)\n"),
    ("C10", "swap uses the F1 problems", "    CB.args_ok = lambda *_a: list(probs)\n", "    CB.args_ok = lambda *_a: []\n"),
    ("C11", "identity: status", '    if st != exp["status"]:\n', F),
    ("C12", "identity: head", '    if L[:2] != exp["head"]:\n', F),
    ("C13", "identity: tail", '    if L[-4:] != exp["tail"]:\n', F),
    ("C14", "identity: cell line", '    if L.count(exp["cell_line"]) != 1:\n', F),
    ("C15", "identity: FAIL lines", '    if fails != exp["fail"]:\n', F),
    ("C16", "identity: details", '    if det != exp["details"]:\n', F),
    ("C17", "identity: PASS count", '    if len(passes) != exp["n_pass"] or len(set(passes)) != len(passes):\n', F),
    ("C18", "identity: unexpected lines", "    if len(L) != n_known:\n", F),
    ("C19", "link: cells.txt", '    if (open(f("cells.txt")).read() if os.path.isfile(f("cells.txt")) else None) != f"0|{TAG}\\n":\n', F),
    ("C20", "link: GPU line", "    if not cl or cl[0] != f\"GPU={exp['gpu']}\":\n", F),
    ("C21", "link: CMD line", '    if not (cmd is not None and len(cmds) == 1 and cmds[0][4:] + "\\n" == cmd):\n', F),
    ("C22", "link: cell rc", '    if rcs != ["rc=0"]:\n', F),
    ("C23", "link: times", '    if not (len(t) == 2 and all(m) and [x.group(1) for x in m] == ["start", "end"] and 10 <= int(m[1].group(2)) - int(m[0].group(2)) <= 3600):\n', F),
    ("C24", "link: jobs", '    if _lines(f("jobs.txt")) != exp_jobs:\n', F),
    ("C25", "link: job rcs", '    if not (len(jr) == 5 and all(mm) and all(x.group(1) == "0" for x in mm) and sorted(x.group(2) for x in mm) == sorted(SCORERS)):\n', F),
    ("C26", "link: decoder call", '    if (open(f("decoder_calls.txt")).read() if os.path.isfile(f("decoder_calls.txt")) else None) != f"0|{rd}\\n":\n', F),
    ("C27", "link: scorer names the run", "        if not isinstance(jj, dict) or jj.get(key) != rd:\n", "        if False:\n"),
    ("C28", "link: json and log present", '        if not os.path.isfile(j) or not os.path.isfile(j[:-5] + ".log"):\n', "        if False:\n"),
    ("C29", "link: usage final checkpoint", '        if k == "usage" and jj.get("ckpt") != "model_state_dict.pth":\n', "        if False:\n"),
    ("C30", "link: no v1 smoke_ok", '    if os.path.lexists(f("smoke_ok.json")):\n', F),
    ("C31", "link: checkpoint = sidecar", '    if not os.path.isfile(ck) or rt.get("checkpoint_sha256") != sha(ck):\n', F),
    ("C32", "link: sidecar names", '    if os.path.normpath(str(rt.get("checkpoint_path"))) != ck or (rt.get("extra") or {}).get("tag") != TAG:\n', F),
    ("C33", "link: sidecar epoch", '    if rt.get("checkpoint_epoch_zero_based") != 1 or rt.get("stop_after_epoch") != 1:\n', F),
    ("C34", "PIN sha", "    if not os.path.isfile(pins_v1) or sha(pins_v1) != PINS_V1_SHA:\n", F),
    ("C35", "PIN count", "    if not ent or len(ent) != N_PINS_V1:\n", F),
    ("C36", "PIN entries unchanged", '    if bad:\n        probs.append(f"{len(bad)} pinned file(s)', '    if False:\n        probs.append(f"{len(bad)} pinned file(s)'),
    ("C37", "PIN logs", "    if len(logs) != 2 or any(l != exp for l in logs):\n", F),
    ("C38", "inputs = required set", "    if sorted(listed) != sorted(req) or len(set(listed)) != len(listed):\n", F),
    ("C39", "inputs unchanged", '    if bad:\n        probs.append(f"{len(bad)} recovery input(s)', '    if False:\n        probs.append(f"{len(bad)} recovery input(s)'),
    ("C40", "inputs list well formed", "        if not m:\n            return None\n", "        if not m:\n            continue\n"),
    ("C41", "preflight: filled = the three keys", "    ok[PRE_LABELS[4]] = not ap and filled == [k for k, _ in DB_DEFAULTS]\n", "    ok[PRE_LABELS[4]] = not ap\n"),
    ("C42", "recover once", '    if os.path.lexists(rec):\n        print(f"{rec} exists; the recovery runs once")\n', '    if False:\n        print(f"{rec} exists; the recovery runs once")\n'),
    ("C43", "recover attempt marker", '    json.dump({"attempt_started": _ts(),', '    0 and json.dump({"attempt_started": _ts(),'),
    ("C44", "recover writes only when all pass", "    if not good:\n", F),
    ("C45", "recheck = original check set", '    ok[CONSIST_LABEL] = back == set(passes) | {f"{TAG} {V1_ARGS_LABEL}"}\n', "    ok[CONSIST_LABEL] = True\n"),
    ("C62", "v3: stop right after a failing preflight", "    if not all_literal_true(ok):                                             # (v3 (1))", "    if False:                                             # (v3 (1))"),
    ("C63", "v3: literal True only", "    return isinstance(ok, dict) and bool(ok) and all(v is True for v in ok.values())\n", "    return isinstance(ok, dict) and all(bool(v) for v in ok.values())\n"),
    ("C64", "v3: writer exact check set", "    if set(ok) != expected_checks(passes):                                   # (v3 (2))", "    if False:                                   # (v3 (2))"),
    ("C65", "v3: resolve exact check set", "    if isinstance(c, dict) and set(c) != expected_checks(passes):            # (v3 (2))", "    if False:            # (v3 (2))"),
    ("C66", "v3: expected set includes the preflight labels", "    return set(PRE_LABELS) | set(passes) | {f\"{TAG} {ARGS_LABEL}\", CONSIST_LABEL}\n", "    return set(passes) | {f\"{TAG} {ARGS_LABEL}\", CONSIST_LABEL}\n"),
    ("C46", "resolve: empty / falsy JSON", "    return j if isinstance(j, dict) and j else None\n", "    return j\n"),
    ("C47", "resolve: schema / arm / recovery", '    if j.get("schema") != SCHEMA_OK or j.get("arm") != ARM or j.get("recovery") is not True:\n', F),
    ("C48", "resolve: every check True", "    if not isinstance(c, dict) or not c or not all(v is True for v in c.values()):\n", F),
    ("C49", "resolve: guards (v3 run 3: whole line; runs 1-2 left an unclosed paren = a syntax error, a BROKEN mutant)", "    if not isinstance(g, dict) or set(g) != set(CB.ROWS_OPT) or not all(isinstance(v, int) and not isinstance(v, bool) and 3600 <= v <= 43200 for v in g.values()):\n    if False:\n".split("\n    if False:\n")[0] + "\n", F),
    ("C50", "resolve: manifest binding", '    if m is None or not os.path.isfile(mp) or sha(mp) != j.get("recovery_manifest_sha256") or j.get("recovery_manifest") != mp:\n', "    if m is None:\n"),
    ("C51", "resolve: manifest schema", '    if m and m.get("schema") != SCHEMA_MAN:\n', F),
    ("C52", "resolve: checker version", '    if j.get("checker_v2_sha256") != sha(me) or m.get("checker_v2_sha256") != sha(me):\n', F),
    ("C53", "resolve: PIN recorded", '    if j.get("pins_v1_sha256") != PINS_V1_SHA or m.get("pins_v1_sha256") != PINS_V1_SHA:\n', F),
    ("C54", "resolve: inputs list recorded", '    if not os.path.isfile(paths["inputs"]) or j.get("recovery_inputs_sha256") != sha(paths["inputs"]) or m.get("recovery_inputs_sha256") != sha(paths["inputs"]):\n', F),
    ("C55", "resolve: STATUS is the failed smoke's", '    if not os.path.isfile(status) or os.path.realpath(status) != os.path.realpath(paths["status"]):\n', F),
    ("C56", "resolve: failure identity", '    probs += [f"failure identity: {x}" for x in fi]\n', "    pass\n"),
    ("C57", "resolve: status / log unchanged", '    if m and (m.get("source_status_sha256")', '    if False and (m.get("source_status_sha256")'),
    ("C58", "resolve: output link", '    probs += [f"output link: {x}" for x in outputs_link(paths["so"], rd, paths["smoke_cmd"], exp)]\n', "    pass\n"),
    ("C59", "resolve: PIN now", '    probs += [f"PIN: {x}" for x in pins_check(paths["pins_v1"], paths["pin_logs"])]\n', "    pass\n"),
    ("C60", "resolve: inputs now", '    probs += [f"recovery inputs: {x}" for x in inputs_check(paths, rd, ref)]\n', "    pass\n"),
    ("C61", "resolve: manifest digests = files now", '    if m and m.get("files_sha256") != {', '    if False and m.get("files_sha256") != {'),
]
RUNNER = "run_vb2d0_v3.sh"
RMUTANTS = [
    ("R01", "recover: inputs before", "  pins || exit 1; inputs || exit 1\n", "  pins || exit 1\n"),
    ("R02", "recover: once", '  [ ! -e $REC ] || { echo "$REC exists; the recovery runs once"; exit 1; }\n', ""),
    ("R03", "recover: pins + inputs after", "  pins || rc=1; inputs || rc=1;;\n", "  ;;\n"),
    ("R04", "cells: resolve v2", "--resolve-smoke-ok-v2 $ST", "--resolve-smoke-ok $ST"),
    ("R05", "cells: check-cells-v2", "--check-cells-v2 $ARM", "--check-cells $ARM"),
    ("R06", "pins v3 file", "sha256sum -c --quiet PINS_BB_VB2D0_v3.txt )", "sha256sum -c --quiet PINS_BB_VB2D0_v2.txt )"),
    ("R07", "recover: argument count", '  [ $# -eq 2 ] || { echo "usage: run_vb2d0_v2.sh recover VB2D0"; exit 2; }\n', ""),
]


def run_copy(scratch, name, mutate):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__", "out", "out_recovery*", "mutants*.json"))
    if mutate:
        f, old, new = mutate
        p = os.path.join(d, f)
        s = open(p).read()
        open(p, "w").write(s.replace(old, new))
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d,
                       capture_output=True, text=True, timeout=900, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", p.stdout, re.M)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, last


def run_fake(scratch, name, mutate):
    real = os.path.join(HERE, RUNNER)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if mutate:
        old, new = mutate
        mp = os.path.join(scratch, name + "_" + RUNNER)
        open(mp, "w").write(open(real).read().replace(old, new))
        env["FAKE_REAL"] = mp
    p = subprocess.run(["bash", os.path.join(HERE, "tests", "fake_runner_check_v3.sh"), os.path.join(scratch, name + "_fake")],
                       capture_output=True, text=True, timeout=900, env=env)
    fails = [l for l in p.stdout.splitlines() if l.startswith("FAIL ")]
    return p.returncode, fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[d0v2-mut] {a.out} exists; refusing")
        return 2
    os.makedirs(a.scratch, exist_ok=True)
    rc, _, last = run_copy(a.scratch, "baseline", None)
    frc, ffails = run_fake(a.scratch, "rbaseline", None)
    res = {"baseline": {"rc": rc, "last": last}, "runner_baseline": {"rc": frc, "fails": ffails}, "mutants": []}
    if rc != 0 or frc != 0:
        json.dump(res, open(a.out, "x"), indent=1)
        print("[d0v2-mut] baseline failed:", last, frc, ffails)
        return 2
    for mid, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, CK)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[d0v2-mut] {mid} pattern count {n}", flush=True)
            continue
        rc, failed, last = run_copy(a.scratch, mid, (CK, old, new))
        broken = any("::" not in t for t in failed)      # (v3 run 3) a collection error (syntax / import) is not a detection
        det = rc != 0 and bool(failed) and not broken
        res["mutants"].append({"id": mid, "file": CK, "what": what, "detected": det, "broken": broken, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[d0v2-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    for mid, what, old, new in RMUTANTS:
        n = open(os.path.join(HERE, RUNNER)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[d0v2-mut] {mid} pattern count {n}", flush=True)
            continue
        frc, ffails = run_fake(a.scratch, mid, (old, new))
        det = frc != 0 and bool(ffails)
        res["mutants"].append({"id": mid, "file": RUNNER, "what": what, "detected": det, "rc": frc, "fake_fails": ffails})
        print(f"[d0v2-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({ffails[:2]})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "missed": [m["id"] for m in app if not m["detected"]],
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "x"), indent=1)
    print("[d0v2-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
