"""TCX mutation battery (2026-11-28). Each mutant disables ONE whole gate condition in a COPY of stageTCX (never the real tree; out/ is
not copied) and runs the copy's tests (TCX_DIR=<copy>, test_runner_cells_refusals excluded: it calls the real runner; run 1 (mutants_tcx_run1.json) used -k 'not runner', which also
deselected the rc / route test, so those two mutants were MISSED for that reason). A mutant counts as
DETECTED only when pytest exits 1 with at least one failed test and no collection error. The unmutated copy must pass first (baseline).
Usage: run_tcx_mutants.py OUT.json   (exit 0 when the baseline passes and every mutant is detected)"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

T = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
MUTANTS = [
    ("N1 header", "nest_gate.py", 'ok["N1 same log.csv header"] = bool(hn) and hn == hr', 'ok["N1 same log.csv header"] = True'),
    ("N2 reference rows", "nest_gate.py",
     'ok[f"N2 reference rows = epochs 0..{upto}"] = ei_r is not None and [r[ei_r] for r in rr] == [str(e) for e in range(upto + 1)]',
     'ok[f"N2 reference rows = epochs 0..{upto}"] = True'),
    ("N3 rows", "nest_gate.py", 'bad = [e for e in range(upto + 1) if not (e < len(rn) and e < len(rr) and rn[e] == rr[e])]', 'bad = []'),
    ("N4 tensors", "nest_gate.py", 'same = os.path.isfile(pn) and os.path.isfile(pr) and bool(CS.check_equal(pn, pr))', 'same = True'),
    ("N5 sidecar", "nest_gate.py", 'ok[f"N5 new e{e:03d} bytes = its runtime sidecar sha"] = sidecar_ok(pn)',
     'ok[f"N5 new e{e:03d} bytes = its runtime sidecar sha"] = True'),
    ("C rc", "check_tcx.py", 'ok[f"{tag} runner rc 0"] = rc.get(tag) == 0', 'ok[f"{tag} runner rc 0"] = True'),
    ("C route", "check_tcx.py", 'ok[f"{tag} cell log names the round-7 route"] = ROUTE_LINE in txt',
     'ok[f"{tag} cell log names the round-7 route"] = True'),
    ("C missing key", "check_tcx.py", 'ok[f"{tag} no 11-24 CPD reference key missing"] = not missing',
     'ok[f"{tag} no 11-24 CPD reference key missing"] = True'),
    ("C differing line", "check_tcx.py", 'differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])', 'differ = []'),
    ("C explicit values", "check_tcx.py", 'ok[f"{tag} args {k} = {v}"] = k in a and value(a[k], k) == v', 'ok[f"{tag} args {k} = {v}"] = True'),
    ("C log epochs", "check_tcx.py",
     'ok[f"{tag} log.csv epochs 0..{stop} in order"] = [r_.get("epoch") for r_ in rows] == [str(e) for e in range(stop + 1)]',
     'ok[f"{tag} log.csv epochs 0..{stop} in order"] = True'),
    ("C train columns", "check_tcx.py",
     'ok[f"{tag} log.csv train_* columns = the 11-24 reference set, train_loss included"] = got_train == ref_train and "train_loss" in ref_train',
     'ok[f"{tag} log.csv train_* columns = the 11-24 reference set, train_loss included"] = True'),
    ("C train finite", "check_tcx.py",
     'all(finite(r_.get(k)) for r_ in rows for k in ref_train)', 'True'),
    ("G1 status", "smoke_gate_tcx.py", 'ok["G1 smoke tmux status rc=0"] = "rc=0" in st and not any(l.startswith("rc=") and l != "rc=0" for l in st)',
     'ok["G1 smoke tmux status rc=0"] = True'),
    ("G1 log line", "smoke_gate_tcx.py",
     'ok["G1 tmux log has \'[tcx] smoke ok\' and TMUX_RUN_RC=0"] = any(l.startswith("[tcx] smoke ok") for l in tail) and "TMUX_RUN_RC=0" in tail',
     'ok["G1 tmux log has \'[tcx] smoke ok\' and TMUX_RUN_RC=0"] = True'),
    ("G2 tags", "smoke_gate_tcx.py", 'ok["G2 smoke_ok.json names exactly the two smoke tags"] = sj.get("tags") == tags',
     'ok["G2 smoke_ok.json names exactly the two smoke tags"] = True'),
    ("G2 bound run dir", "smoke_gate_tcx.py", 'bound[k] = len(main) == 1 and not wt and rds.get(k) == main[0]', 'bound[k] = True'),
    ("G2 distinct runs", "smoke_gate_tcx.py", 'ok["G2 tau and nest run dirs differ"] = bool(rds.get("tau")) and rds.get("tau") != rds.get("nest")',
     'ok["G2 tau and nest run dirs differ"] = True'),
    ("G2 exact check set", "smoke_gate_tcx.py", 'set(rec_checks) == want_keys and', ''),
    ("G2 guard recompute", "smoke_gate_tcx.py", 'g == want_g and 7200 <= g <= 43200', '7200 <= g <= 43200'),
    ("G2 tau binding", "smoke_gate_tcx.py",
     'ok["G2 tau evidence bound to the tau command / e004 checkpoint / epoch 4 and re-evaluated all True"] = good',
     'ok["G2 tau evidence bound to the tau command / e004 checkpoint / epoch 4 and re-evaluated all True"] = True'),
    ("G2 nest binding", "smoke_gate_tcx.py",
     'ok["G2 nest record bound to the nest run / 11-24 CPD Flickr s42 / upto 9 and re-run all True"] = good',
     'ok["G2 nest record bound to the nest run / 11-24 CPD Flickr s42 / upto 9 and re-run all True"] = True'),
    ("G4 moved", "smoke_gate_tcx.py",
     'ok["G4 every smoke-time entry outside the launcher set unchanged in the current PIN list"] = bool(keep) and not moved',
     'ok["G4 every smoke-time entry outside the launcher set unchanged in the current PIN list"] = True'),
    ("G4 verify now", "smoke_gate_tcx.py",
     'ok["G4 current PIN list verifies against the files now"] = all(os.path.isfile(p) and sha(p) == h for p, h in b.items())',
     'ok["G4 current PIN list verifies against the files now"] = True'),
    ("gen old CPD", "gen_tcx.py",
     'ok[f"{ds} BASE construction at s42 (11-24 tag, stop {PRIMARY[ds]}) = the 11-24 CPD command file byte for byte"] = rebuilt == old',
     'ok[f"{ds} BASE construction at s42 (11-24 tag, stop {PRIMARY[ds]}) = the 11-24 CPD command file byte for byte"] = True'),
    ("gen file set", "gen_tcx.py",
     'ok["exactly the 20 generated command files in cmds/"] = sorted(os.listdir(os.path.join(HERE, "cmds"))) == sorted(k + ".cmd" for k in cmds)',
     'ok["exactly the 20 generated command files in cmds/"] = True'),
    ("E manifest sha", "smoke_evidence.py", "    if sha(man_p) != want:", "    if False:"),
    ("E file hashes", "smoke_evidence.py", "bad = [f for f, h in man[\"files\"].items() if not os.path.isfile(f) or sha(f) != h]", "bad = []"),
]


def copy_tree(dst):
    shutil.copytree(T, dst, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*"))


def run_tests(d, base):
    env = dict(os.environ, TCX_DIR=d)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", os.path.join(base, "pt"),
                        os.path.join(d, "tests", "test_tcx.py"), "-k", "not test_runner_cells_refusals"], capture_output=True, text=True, env=env, timeout=1800)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return r.returncode, tail


def main(argv):
    if len(argv) != 2 or os.path.exists(argv[1]):
        print(__doc__)
        return 2
    res = {"mutants": []}
    with tempfile.TemporaryDirectory(dir="/tmp/claude-1003") as tmp:
        b = os.path.join(tmp, "base", "stageTCX")
        copy_tree(b)
        rc, tail = run_tests(b, os.path.join(tmp, "base"))
        res["baseline"] = {"rc": rc, "tail": tail, "pass": rc == 0}
        print("baseline", rc, tail)
        for i, (name, f, old, new) in enumerate(MUTANTS):
            d = os.path.join(tmp, f"m{i:02d}", "stageTCX")
            copy_tree(d)
            p = os.path.join(d, f)
            s = open(p).read()
            n = s.count(old)
            if n != 1:
                res["mutants"].append({"name": name, "file": f, "applied": False, "count": n, "detected": False})
                print(f"[NOT APPLIED x{n}] {name}")
                continue
            with open(p, "w") as fh:
                fh.write(s.replace(old, new))
            assert open(p).read() != s
            rc, tail = run_tests(d, os.path.join(tmp, f"m{i:02d}"))
            det = rc == 1 and re.search(r"\b\d+ failed\b", tail) is not None and "error" not in tail
            res["mutants"].append({"name": name, "file": f, "applied": True, "rc": rc, "tail": tail, "detected": det})
            print(f"[{'DETECTED' if det else 'MISSED'}] {name}: rc {rc} {tail}")
    nd = sum(m["detected"] for m in res["mutants"])
    res["summary"] = f"{nd}/{len(MUTANTS)} detected; baseline {'pass' if res['baseline']['pass'] else 'FAIL'}"
    print(res["summary"])
    json.dump(res, open(argv[1], "w"), indent=1)
    return 0 if res["baseline"]["pass"] and nd == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
