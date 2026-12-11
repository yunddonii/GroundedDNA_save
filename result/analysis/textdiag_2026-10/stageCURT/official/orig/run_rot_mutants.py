"""(2026-12-03) Small mutant battery on the NEW wiring only (rot_interp, rot_verify, rot_table). Each mutant is applied to a scratch COPY of
the three tools + tests (never the shared tree); the copy's three focused test files are run; DETECTED iff pytest rc == 1, the declared
test (node id substring) is among the FAILED lines and no collection error occurred. A positive control (unmutated copy) must pass.
Usage: run_rot_mutants.py SCRATCH_DIR BASETEMP_ROOT OUT.json   (exclusive OUT)"""
import json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = ["rot_interp.py", "rot_verify.py", "rot_table.py"]
TESTS = ["tests/test_rot_interp.py", "tests/test_rot_verify.py", "tests/test_rot_table.py"]
M = [  # id, file, what, old, new, expected failing test (substring of the node id)
    ("M01", "rot_interp.py", "adapt order check", "    if got != want_p:\n", "    if sorted(got) != sorted(want_p):\n", "test_adapt_refusals[perm]"),
    ("M02", "rot_interp.py", "E ignores the judged mask", "    E = sum(int((oq & (cq == c)).sum()) * int((og & (cg == c)).sum())",
     "    E = sum(int((cq == c).sum()) * int((cg == c).sum())", "test_pair_block_equals_brute_force"),
    ("M03", "rot_interp.py", "TP not grouped by code", "    TP = shared_pairs(Mq, Mg, cq, cg)\n",
     "    TP = shared_pairs(Mq, Mg, np.zeros(len(Mq), np.int64), np.zeros(len(Mg), np.int64))\n", "test_pair_block_equals_brute_force"),
    ("M04", "rot_interp.py", "judged-exclusion denominator", "float(1.0 - jsum[n] / (nq * ng))", "float(1.0 - jsum[n] / (nq * nq))", "test_a_layer_chunked_equals_full"),
    ("M05", "rot_interp.py", "gallery offset in the population table", "    gi = np.arange(nq, nq + ng)\n", "    gi = np.arange(nq - 1, nq + ng - 1)\n",
     "test_a_layer_chunked_equals_full"),
    ("M06", "rot_interp.py", "s_rand statistic", "        sr.append(Sx.mean(1))\n", "        sr.append(Sx.max(1))\n", "test_cs_model_chunked_equals_full"),
    ("M07", "rot_interp.py", "CS keep rule", "    return n_caps[:nq] >= 1, n_caps[nq:] >= 1\n", "    return n_caps[:nq] >= 0, n_caps[nq:] >= 0\n", "test_keep_rows"),
    ("M08", "rot_verify.py", "args rule: extra changed keys", "    if extra:\n", "    if False:\n", "test_args_rule_negative[0]"),
    ("M09", "rot_verify.py", "args rule: evaluation value", '"evaluation": "False"', '"evaluation": "True"', "test_rule_constants"),
    ("M10", "rot_verify.py", "static: P / L order", '        if [r["role"] for r in rs] != ["P", "L"] or [r["expect"]["epoch"] for r in rs] != [DS[k][2], L_EP]:\n',
     "        if False:\n", "test_static_negative[0]"),
    ("M11", "rot_verify.py", "wiring: w_v absent", ' and "w_v" not in t):', "):", "test_encode_negative[mut8]"),
    ("M12", "rot_table.py", "RO contract: seeds", '    assert len(on) == 2 and [int(r["seed"]) for r in on] == [42, 42], f"{what}: ours_on {[r.get(\'seed\') for r in on]}"\n',
     '    assert len(on) == 2, what\n', "test_ro_contract_negative[1]"),
    ("M13", "rot_table.py", "label: training-length difference", "it includes a training-length difference", "it includes a difference", "test_table_pass_and_labels"),
    ("M14", "rot_interp.py", "official population needs the release flag", "    if not released:\n", "    if False:\n", "test_official_population_requires_release"),
    ("M15", "rot_interp.py", "guard covers database.txt", 'os.path.basename(p) in ("test.txt", "database.txt")', 'os.path.basename(p) in ("test.txt",)', "test_forbid_official_lists"),
    ("M16", "rot_verify.py", "interp gate: population", '        r["sr_population"] = (s["population"]["kind"], s["population"]["n_query"], s["population"]["n_gallery"]) == ("official", *EXPECT_N[k])\n',
     '        r["sr_population"] = True\n', "test_interp_negative[mut1]"),
    ("M17", "rot_verify.py", "builder: passing refit cell", ' and c.get("ok") is True for c in cells["cells"])', ' for c in cells["cells"])', "test_build_refuses[mut1]"),
    ("M18", "rot_interp.py", "validation codes unchanged by GF", "            if not np.array_equal(dna, np.asarray(z[side + \"_dna\"]).astype(np.int8)):\n",
     "            if False:\n", "test_validation_population_and_sr_npz"),
]


def run(d, bt):
    env = {**os.environ, "OMP_NUM_THREADS": "8", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONDONTWRITEBYTECODE": "1"}; env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "-rf"] + [os.path.join(d, t) for t in TESTS],
                       cwd=d, env=env, capture_output=True, text=True, timeout=1200)
    failed = re.findall(r"^FAILED (\S+)", r.stdout, re.M); errors = re.findall(r"^ERROR (\S+)", r.stdout, re.M)
    shutil.rmtree(bt, ignore_errors=True)
    return r.returncode, failed, errors, r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else []


def copy(dst):
    os.makedirs(os.path.join(dst, "tests"))
    for f in FILES + TESTS:
        shutil.copy2(os.path.join(HERE, f), os.path.join(dst, f))


def main():
    scr, btr, out = sys.argv[1:4]; assert not os.path.exists(out) and not os.path.exists(scr), (out, scr)
    t0 = time.time(); rec = {"tool": os.path.abspath(__file__), "mutants": []}
    os.makedirs(btr, exist_ok=True)      # pytest creates --basetemp itself but not its parent (first run: 98 setup errors, PC failed)
    pc = os.path.join(scr, "PC"); copy(pc); rc, f, e, tail = run(pc, os.path.join(btr, "PC"))
    rec["positive_control"] = {"rc": rc, "failed": f, "errors": e, "tail": tail, "ok": rc == 0 and not f and not e}
    print("PC", rec["positive_control"]["ok"], tail, flush=True)
    for mid, fn, what, old, new, expect in M:
        d = os.path.join(scr, mid); copy(d); p = os.path.join(d, fn); s = open(p).read()
        n = s.count(old); r = {"id": mid, "file": fn, "what": what, "expect": expect, "applied": n == 1}
        if n == 1:
            open(p, "w").write(s.replace(old, new))
            rc, f, e, tail = run(d, os.path.join(btr, mid))
            r.update(rc=rc, failed=f, errors=e, tail=tail, detected=bool(rc == 1 and not e and any(expect in x for x in f)))
        else:
            r["detected"] = False
        rec["mutants"].append(r); print(mid, what, "DETECTED" if r["detected"] else "NOT DETECTED", r.get("tail"), flush=True)
        shutil.rmtree(d)
    shutil.rmtree(pc)
    rec["detected"] = sum(m["detected"] for m in rec["mutants"]); rec["n"] = len(M); rec["seconds"] = round(time.time() - t0, 1)
    rec["pass"] = bool(rec["positive_control"]["ok"] and rec["detected"] == rec["n"])
    with open(out, "x") as fh:
        json.dump(rec, fh, indent=1)
    print(f"{rec['detected']}/{rec['n']} detected; positive control {rec['positive_control']['ok']}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
