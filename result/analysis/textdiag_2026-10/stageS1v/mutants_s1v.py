"""Mutant battery for the Stage S1v change (--patch_value_source), run in a SANDBOX COPY of the worktree.

Each mutant disables one whole condition or behaviour of the change; tests/test_routing_key_source.py must fail on
every mutant (and pass on the unmutated sandbox). The real worktree files are hashed before and after to prove that
nothing outside the sandbox was touched.
Usage: mutants_s1.py --sandbox DIR --out report.json
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time

WT = "/home/yschoi/gdna_textdiag"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TEST = ["tests/test_patch_value_source.py", "tests/test_routing_key_source.py"]
WATCH = ["model_siglip2.py", "train_siglip2.py", "config.py"] + TEST

M = "model_siglip2.py"; T = "train_siglip2.py"
MUTANTS = [
    ("V1_values_ignore_patch_value_source", M,
     "            cached_visual_tokens_raw = _dense if _val_dense else _res\n",
     "            cached_visual_tokens_raw = _res\n",
     ["test_dense_keys_and_dense_values_equal_the_b1_path_on_the_dense_tokens", "test_residual_keys_with_dense_values_route_on_residual_and_pool_dense"]),
    ("V3_keys_always_dense_when_they_differ", M,
     "                routing_keys_raw = _dense if _key_dense else _res\n",
     "                routing_keys_raw = _dense\n",
     ["test_residual_keys_with_dense_values_route_on_residual_and_pool_dense"]),
    ("V4_ctor_accepts_dense_values_without_packed_cache", M,
     '        if self.patch_value_source != "residual" and self.routing_key_source == "residual":\n',
     "        if False:\n",
     ["test_model_refuses_dense_values_without_a_packed_cache"]),
    ("V5_ctor_accepts_unknown_value", M,
     '        if self.patch_value_source not in ("residual", "dense"):\n',
     "        if False:\n",
     ["test_model_refuses_an_unknown_value"]),
    ("V6_validator_accepts_dense_with_residual", T,
     '        if pvs != "residual":\n            raise ValueError("--patch_value_source dense needs --routing_key_source',
     '        if False:\n            raise ValueError("--patch_value_source dense needs --routing_key_source',
     ["test_validator_passes_packed_combinations_and_refuses_the_rest"]),
    ("V7_validator_accepts_unknown_value", T,
     '    if pvs not in ("residual", "dense"):\n',
     "    if False:\n",
     ["test_validator_passes_packed_combinations_and_refuses_the_rest"]),
    ("V8_output_label_missing", M,
     '            "patch_value_source":           self.patch_value_source,           # (2026-10-09, Stage S1v)\n',
     "",
     ["test_default_values_are_bit_identical_to_the_stage_s1_model", "test_dense_keys_and_dense_values_equal_the_b1_path_on_the_dense_tokens"]),
]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run_tests(sb):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update({"CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5"})
    p = subprocess.run([PY, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider"] + TEST, cwd=sb, env=env,
                       capture_output=True, text=True, timeout=900)
    failed = sorted(set(re.findall(r"^FAILED \S+::(\S+?)(?:\[| |$)", p.stdout, flags=re.M)))
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]
    return p.returncode, failed, tail


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sandbox", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); t0 = time.time()
    before = {f: sha(os.path.join(WT, f)) for f in WATCH}
    if os.path.exists(a.sandbox):
        shutil.rmtree(a.sandbox)
    shutil.copytree(WT, a.sandbox, symlinks=True, ignore=shutil.ignore_patterns(
        "result", "result_diagnostic", "cache_eval", ".git", "dataset", "docs", "logs", "artifacts", "__pycache__", "*.ipynb"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    where = subprocess.run([PY, "-c", "import model_siglip2, train_siglip2; print(model_siglip2.__file__); print(train_siglip2.__file__)"],
                           cwd=a.sandbox, env=env, capture_output=True, text=True).stdout.split()
    assert all(w.startswith(a.sandbox) for w in where), f"sandbox imports resolve outside the sandbox: {where}"
    rep = {"sandbox": a.sandbox, "imports_resolve_to": where}
    rc, failed, tail = run_tests(a.sandbox)
    rep["unmutated"] = {"rc": rc, "failed": failed, "tail": tail}
    rows = []
    for name, f, old, new, expect in MUTANTS:
        path = os.path.join(a.sandbox, f); pristine = open(os.path.join(WT, f)).read()
        n = pristine.count(old)
        if n != 1:
            rows.append({"mutant": name, "error": f"anchor found {n} times"}); continue
        open(path, "w").write(pristine.replace(old, new, 1))
        rc, failed, tail = run_tests(a.sandbox)
        open(path, "w").write(pristine)
        killed = rc != 0 and len(failed) > 0
        rows.append({"mutant": name, "file": f, "killed": killed, "failed_tests": failed,
                     "expected_killer_failed": any(e in failed for e in expect), "expected": expect, "tail": tail})
        print(f"{name}: killed={killed} expected_killer={rows[-1]['expected_killer_failed']} failed={failed}", flush=True)
    rep["mutants"] = rows
    after = {f: sha(os.path.join(WT, f)) for f in WATCH}
    rep["real_files_unchanged"] = before == after; rep["real_file_sha256"] = after
    rep["summary"] = {"mutants": len(rows), "killed": sum(1 for r in rows if r.get("killed")),
                      "killed_by_expected_test": sum(1 for r in rows if r.get("expected_killer_failed")),
                      "unmutated_pass": rep["unmutated"]["rc"] == 0, "seconds": round(time.time() - t0, 1)}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(rep["summary"], indent=1), "real files unchanged:", rep["real_files_unchanged"])


if __name__ == "__main__":
    main()
