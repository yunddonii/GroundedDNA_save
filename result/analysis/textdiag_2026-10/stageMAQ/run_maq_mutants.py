"""MAQ mutation battery (2026-11-28): each mutant disables ONE whole rule / gate condition in a COPY of stageMAQ (out/ not copied) and
runs the copy's tests (MAQ_DIR=<copy>). DETECTED only when pytest exits 1 with >= 1 failed test and no collection error; the
unmutated copy must pass first. The extraction gates R1-R5 inside maq_extract.main run only on a real checkpoint and are NOT covered here.
Usage: run_maq_mutants.py OUT.json"""
import json, os, re, shutil, subprocess, sys, tempfile
M = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
MUTANTS = [
    ("inactive filter", "maq_score.py", "order = order[np.isfinite(d[order])]", "order = order"),
    ("alpha on d not d2", "maq_score.py", "thr = (ALPHA[rule] ** 2) * d[order[0]]", "thr = ALPHA[rule] * d[order[0]]"),
    ("alpha cap", "maq_score.py", "if d[k] <= thr][:ALPHA_MAX]", "if d[k] <= thr]"),
    ("random excludes original", "maq_score.py", "pool = act[act != orig]", "pool = act"),
    ("precision denominator", "maq_score.py", 'P = c["tp"] / h if h > 0 else None', 'P = c["tp"] / c["sh"] if c["sh"] > 0 else None'),
    ("slot codon shift", "maq_score.py", "(2 * (12 - 3 * m))", "(2 * (13 - 3 * m))"),
    ("K=1 count gate", "maq_score.py", 'gates[f"K=1 {key_ax} counts = SR attempt-2 pairs"] = (', 'gates[f"K=1 {key_ax} counts = SR attempt-2 pairs"] = True or ('),
    ("K=1 AP gate", "maq_score.py", 'gates[f"K=1 A {axn} AP = SR attempt-2"] = abs(mk1 - ref["A"][axn]["ap"]) <= 1e-12',
     'gates[f"K=1 A {axn} AP = SR attempt-2"] = True'),
    ("final = SR gate", "maq_score.py", '"final codes = SR q_dna": np.array_equal(mq["final15"], sr["q_dna"].astype(np.int8))}',
     '"final codes = SR q_dna": True}'),
    ("runtime assert G0", "maq_extract.py", '"disable_global_gate True": bool(getattr(model, "disable_global_gate", False)) is True,',
     '"disable_global_gate True": True,'),
    ("runtime assert gamma", "maq_extract.py", '"codon_residual_gamma 0": float(getattr(model, "codon_residual_gamma", 1.0)) == 0.0,',
     '"codon_residual_gamma 0": True,'),
    ("config path check", "maq_config_bind.py", "    if os.path.realpath(p) != os.path.realpath(declared_path):", "    if False:"),
    ("config sha check", "maq_config_bind.py", "    if got != declared_sha:", "    if False:"),
    ("config missing check", "maq_config_bind.py", "    if p is None:", "    if False:"),
    ("output cap", "maq_output_cap.py", "    ok = not miss and t <= a.cap", "    ok = not miss"),
    ("output missing", "maq_output_cap.py", "    ok = not miss and t <= a.cap", "    ok = t <= a.cap"),
    ("runner 5-slot env", "run_maq.sh", "GDNA_NUM_SEMANTIC_PARTS=5 ", ""),
    ("runner POSTBIO_DUMP unset", "run_maq.sh", "timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP", "timeout --kill-after=60 3600 env -u PYTHONPATH"),
    ("parts guard body", "maq_extract.py", "    if (tot, loc) != (5, 4):", "    if False:"),
    ("parts guard call", "maq_extract.py", "    parts = check_parts(MS)                                                # before any constructor",
     "    parts = {\"num_semantic_parts\": 5, \"num_local_parts\": 4}"),
    ("preflight rc", "maq_preflight_check.py", "    if rc != 3:", "    if False:"),
    ("preflight last line", "maq_preflight_check.py", "    if not lines or lines[-1].strip() != WRAPPER_LAST:", "    if False:"),
    ("preflight stale", "maq_preflight_check.py", "    if os.path.getmtime(record) < started:", "    if False:"),
    ("preflight identity", "maq_preflight_check.py", "        if r.get(k) != v:", "        if False:"),
    ("preflight config", "maq_preflight_check.py", '    if os.path.realpath(str(cb.get("selected", ""))) != os.path.realpath(m["config_pt"]) or cb.get("sha256") != m["config_pt_sha256"]:', "    if False:"),
    ("runner passes the real rc", "run_maq.sh", "maq_preflight_check.py --rc $rc", "maq_preflight_check.py --rc 3"),
]


def run_tests(d, base):
    env = dict(os.environ, MAQ_DIR=d, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", os.path.join(base, "pt"),
                        os.path.join(d, "tests", "test_maq.py")], capture_output=True, text=True, env=env, timeout=1800)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1]


def main(argv):
    if len(argv) != 2 or os.path.exists(argv[1]):
        print(__doc__); return 2
    res = {"mutants": []}
    with tempfile.TemporaryDirectory(dir="/tmp/claude-1003") as tmp:
        b = os.path.join(tmp, "base", "stageMAQ")
        shutil.copytree(M, b, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*"))
        rc, tail = run_tests(b, os.path.join(tmp, "base"))
        res["baseline"] = {"rc": rc, "tail": tail, "pass": rc == 0}
        print("baseline", rc, tail)
        for i, (name, f, old, new) in enumerate(MUTANTS):
            d = os.path.join(tmp, f"m{i:02d}", "stageMAQ")
            shutil.copytree(M, d, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*"))
            p = os.path.join(d, f); s = open(p).read(); n = s.count(old)
            if n != 1:
                res["mutants"].append({"name": name, "applied": False, "count": n, "detected": False}); print("[NOT APPLIED]", name, n); continue
            open(p, "w").write(s.replace(old, new)); assert open(p).read() != s
            rc, tail = run_tests(d, os.path.join(tmp, f"m{i:02d}"))
            det = rc == 1 and re.search(r"\b\d+ failed\b", tail) is not None and "error" not in tail
            res["mutants"].append({"name": name, "file": f, "applied": True, "rc": rc, "tail": tail, "detected": det})
            print(f"[{'DETECTED' if det else 'MISSED'}] {name}: rc {rc} {tail}")
    nd = sum(m["detected"] for m in res["mutants"])
    res["summary"] = f"{nd}/{len(MUTANTS)} detected; baseline {'pass' if res['baseline']['pass'] else 'FAIL'}"
    print(res["summary"]); json.dump(res, open(argv[1], "w"), indent=1)
    return 0 if res["baseline"]["pass"] and nd == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
