"""(2026-12-03) Mutant check of the VALUE REPRODUCTION CHECK (curt_verify.reproduction / compare_record / same / repro; M01-M15) and of
the runner bytecode guard (M16), adapted from
stageROT/official/run_rot_mutants.py. Each mutant weakens ONE condition in a scratch COPY of curt_verify.py (+ curt_table.py, the runner
and the two focused test files, never the shared tree); the replacement must match exactly once. The copy's two test files are run with
python -B, -p no:cacheprovider and a per-mutant --basetemp (removed afterwards). DETECTED iff pytest rc == 1, no ERROR line (collection or
setup error), and the declared test (node-id substring) is among the FAILED lines. A positive control (unmutated copy) must pass (rc 0).
Reads no official file: the tests use synthetic fixtures only.
Usage: run_curt_mutants.py SCRATCH_DIR BASETEMP_ROOT OUT.json   (SCRATCH_DIR must not exist; OUT exclusive)"""
import json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = ["curt_verify.py", "curt_table.py", "run_curt_official.sh"]
TESTS = ["tests/test_curt_verify.py", "tests/test_curt_table.py"]
V = "curt_verify.py"
M = [  # id, file, condition weakened, old, new, expected failing test (substring of the node id)
    ("M01", V, "exactness: tolerance 1e-9 on floats", "    return a == b\n",
     "    return a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9)\n", "test_repro_tiny_difference_not_reproduced"),
    ("M02", V, "a stored field missing in the new record is ignored", "    missing = [k for k in fields if k not in fn]\n", "    missing = []\n",
     "test_repro_missing_field_not_reproduced"),
    ("M03", V, "compare row ignored in the outcome", '        okk = g["reproduced"] and c["reproduced"]\n', '        okk = g["reproduced"]\n',
     "test_repro_any_compare_field_changed_not_reproduced"),
    ("M04", V, "GF run record ignored in the outcome", '        okk = g["reproduced"] and c["reproduced"]\n', '        okk = c["reproduced"]\n',
     "test_repro_any_gf_field_changed_not_reproduced"),
    ("M05", V, "GF exclusions widened to the whole 'full' block (call site; the constant pin stays)",
     "        g = compare_record(sg, ng, EXCL_GF, EXCL_GF_PREFIX)\n", '        g = compare_record(sg, ng, EXCL_GF, ("full",))\n',
     "test_repro_any_gf_field_changed_not_reproduced[full."),
    ("M06", V, "label always LABEL_OK", '"label": LABEL_OK if okk else LABEL_NOT,', '"label": LABEL_OK,', "test_repro_any_gf_field_changed_not_reproduced"),
    ("M07", V, "stored compare row taken by position, not by seed",
     '        sc = one_row(stored_cmp["ours_on"], lambda r: int(r["seed"]) == s, f"stored compare s{s}")\n',
     '        sc = stored_cmp["ours_on"][SEEDS.index(s)]\n', "test_repro_matches_by_seed_not_order"),
    ("M08", V, "NaN equals anything", "    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):\n",
     "    if isinstance(a, float) and isinstance(b, float) and (math.isnan(a) or math.isnan(b)):\n", "test_repro_nan_rules"),
    ("M09", V, "bool branch removed (True == 1)", "    if isinstance(a, bool) or isinstance(b, bool):\n", "    if False:\n", "test_repro_bool_is_not_int"),
    ("M10", V, "all_reproduced = at least one seed", '    out["all_reproduced"] = out["n_reproduced"] == len(SEEDS)\n',
     '    out["all_reproduced"] = out["n_reproduced"] >= 1\n', "test_repro_any_gf_field_changed_not_reproduced"),
    ("M11", V, "compare-record fields R / policy / canonical_rule dropped",
     '        rec = lambda c, row: {"row": row, "R": c["R"], "policy": c["policy"], "canonical_rule": c["canonical_rule"]}\n',
     '        rec = lambda c, row: {"row": row}\n', "test_repro_compare_record_fields"),
    ("M12", V, "stored-run tag filter removed (OFF-arm rows of the same seed match)",
     '        sg = one_row(stored_gf["runs"], lambda r: int(r["seed"]) == s and f"_{ORIG_STEM}_s{s}+bs" in str(r["run"]), f"stored GF s{s}")\n',
     '        sg = one_row(stored_gf["runs"], lambda r: int(r["seed"]) == s, f"stored GF s{s}")\n', "test_repro_equal_values_reproduced"),
    ("M13", V, "new compare may carry an OFF arm / baselines",
     '    assert new_cmp.get("ours_off") in ([], None) and new_cmp.get("baselines") == {}, "new compare: ours_off / baselines present"\n',
     "    pass\n", "test_repro_incomplete_inputs_raise[new_cmp_offarm]"),
    ("M14", V, "the check becomes a gate (repro returns False when a seed is not reproduced)",
     '    print(json.dumps({s: v["status"] for s, v in out["seeds"].items()}))\n    return True\n',
     '    print(json.dumps({s: v["status"] for s, v in out["seeds"].items()}))\n    return out["all_reproduced"]\n',
     "test_repro_phase_writes_record_whatever_the_outcome"),
    ("M15", V, "the record is not written exclusively (a second run overwrites)",
     '    with open(os.path.join(OFF, "repro", "value_reproduction.json"), "x") as f:\n',
     '    with open(os.path.join(OFF, "repro", "value_reproduction.json"), "w") as f:\n', "test_repro_phase_writes_record_whatever_the_outcome"),
    ("M16", "run_curt_official.sh", "runner python without -B ('-I' ignores PYTHONDONTWRITEBYTECODE)",
     'PY="/home/yschoi/.conda/envs/dna_hashing/bin/python -B"; ', 'PY="/home/yschoi/.conda/envs/dna_hashing/bin/python"; ', "test_runner_writes_no_bytecode"),
]


def run(d, bt):
    env = {**os.environ, "OMP_NUM_THREADS": "8", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONDONTWRITEBYTECODE": "1"}
    for k in ("PYTHONPATH", "CURT_VERIFY_DIR", "CURT_OFF_TEST"):
        env.pop(k, None)
    r = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "-rfE"] + [os.path.join(d, t) for t in TESTS],
                       cwd=d, env=env, capture_output=True, text=True, timeout=900)
    failed = re.findall(r"^FAILED (\S+)", r.stdout, re.M); errors = re.findall(r"^ERROR (\S+)", r.stdout, re.M)
    shutil.rmtree(bt, ignore_errors=True)
    return r.returncode, failed, errors, r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else []


def copy(dst):
    os.makedirs(os.path.join(dst, "tests"))
    for f in FILES + TESTS:
        shutil.copy2(os.path.join(HERE, f), os.path.join(dst, f))


def main():
    scr, btr, out = sys.argv[1:4]; assert not os.path.exists(out) and not os.path.exists(scr), (out, scr)
    assert not os.path.abspath(scr).startswith(HERE) and not os.path.abspath(btr).startswith(HERE), "scratch / basetemp must be outside the package"
    t0 = time.time(); rec = {"tool": os.path.abspath(__file__), "detection_rule": "pytest rc == 1, no ERROR line, declared test among FAILED", "mutants": []}
    os.makedirs(btr, exist_ok=True)
    pc = os.path.join(scr, "PC"); copy(pc); rc, f, e, tail = run(pc, os.path.join(btr, "PC"))
    rec["positive_control"] = {"rc": rc, "failed": f, "errors": e, "tail": tail, "ok": rc == 0 and not f and not e}
    print("PC", rec["positive_control"]["ok"], tail, flush=True)
    for mid, fn, what, old, new, expect in M:
        d = os.path.join(scr, mid); copy(d); p = os.path.join(d, fn); s = open(p).read()
        n = s.count(old); r = {"id": mid, "file": fn, "what": what, "expect": expect, "replacements": n, "applied": n == 1}
        if n == 1:
            with open(p, "w") as fh:
                fh.write(s.replace(old, new))
            rc, f, e, tail = run(d, os.path.join(btr, mid))
            r.update(rc=rc, n_failed=len(f), failed_expected=[x for x in f if expect in x][:5], errors=e, tail=tail,
                     detected=bool(rc == 1 and not e and any(expect in x for x in f)))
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
