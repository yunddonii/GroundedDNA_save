"""Mutant battery for the Stage S1 change (--routing_key_source), run in a SANDBOX COPY of the worktree.

Each mutant disables one whole condition or behaviour of the change; tests/test_routing_key_source.py must fail on
every mutant (and pass on the unmutated sandbox). The real worktree files are hashed before and after to prove that
nothing outside the sandbox was touched.
Usage: mutants_s1.py --sandbox DIR --out report.json
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time

WT = "/home/yschoi/gdna_textdiag"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TEST = "tests/test_routing_key_source.py"
WATCH = ["model_siglip2.py", "train_siglip2.py", "config.py", TEST]

M = "model_siglip2.py"; T = "train_siglip2.py"
MUTANTS = [
    ("M1_values_take_the_key_half", M,
     "            cached_visual_tokens_raw = cached_visual_tokens_raw[..., :int(_hv)]\n",
     "            cached_visual_tokens_raw = cached_visual_tokens_raw[..., int(_hv):]\n",
     ["test_packed_residual_equals_residual_on_the_value_half", "test_packed_dense_routes_on_keys_and_pools_values"]),
    ("M2_key_routing_branch_dead", M,
     "        elif routing_keys_raw is not None:\n",
     "        elif False:\n",
     ["test_packed_dense_routes_on_keys_and_pools_values"]),
    ("M3_packed_dense_never_sets_keys", M,
     '            if self.routing_key_source == "packed_dense":\n                routing_keys_raw = _keys\n',
     '            if self.routing_key_source == "never":\n                routing_keys_raw = _keys\n',
     ["test_packed_dense_routes_on_keys_and_pools_values"]),
    ("M4_no_width_check_in_packed_modes", M,
     "            if _hv is None or int(cached_visual_tokens_raw.shape[-1]) != 2 * int(_hv):\n",
     "            if False:\n",
     ["test_packed_modes_refuse_unpacked_tokens"]),
    ("M5_default_accepts_packed_tokens", M,
     "        elif use_cached and _hv is not None and int(cached_visual_tokens_raw.shape[-1]) == 2 * int(_hv):\n",
     "        elif False:\n",
     ["test_residual_refuses_packed_tokens"]),
    ("M6_live_path_not_refused", M,
     '            if not use_cached:\n                raise ValueError("--routing_key_source packed_* needs cached',
     '            if False:\n                raise ValueError("--routing_key_source packed_* needs cached',
     ["test_packed_modes_refuse_the_live_encoder_path"]),
    ("M7_ctor_router_type_unchecked", M,
     '            if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":\n                raise ValueError("--routing_key_source packed_* supports',
     '            if False:\n                raise ValueError("--routing_key_source packed_* supports',
     ["test_model_constructor_refuses_conflicts"]),
    ("M8_ctor_flag_conflicts_unchecked", M,
     '            for _flag in ("residualize_visual_for_routing", "visual_adapter_after_router", "bidirectional_token_prune"):\n',
     "            for _flag in ():\n",
     ["test_model_constructor_refuses_conflicts"]),
    ("M9_ctor_unknown_value_accepted", M,
     '        if self.routing_key_source not in ("residual", "packed_residual", "packed_dense"):\n            raise ValueError(f"--routing_key_source must be',
     '        if False:\n            raise ValueError(f"--routing_key_source must be',
     ["test_model_constructor_refuses_an_unknown_value"]),
    ("M10_validator_router_type_unchecked", T,
     '    if str(getattr(args, "router_type", "sinkhorn")) != "sinkhorn":\n        raise ValueError(f"--routing_key_source {src} supports',
     '    if False:\n        raise ValueError(f"--routing_key_source {src} supports',
     ["test_validator_refuses_conflicts"]),
    ("M11_validator_flag_conflicts_unchecked", T,
     '    for flag in ("residualize_visual_for_routing", "visual_adapter_after_router", "bidirectional_token_prune"):\n        if bool(getattr(args, flag, False)):\n            raise ValueError(f"--routing_key_source {src} is incompatible',
     '    for flag in ():\n        if bool(getattr(args, flag, False)):\n            raise ValueError(f"--routing_key_source {src} is incompatible',
     ["test_validator_refuses_conflicts"]),
    ("M12_validator_unknown_value_accepted", T,
     '    if src not in ("residual", "packed_residual", "packed_dense"):\n        raise ValueError(f"--routing_key_source must be residual|packed_residual|packed_dense (got',
     '    if False:\n        raise ValueError(f"--routing_key_source must be residual|packed_residual|packed_dense (got',
     ["test_validator_refuses_an_unknown_value_from_a_namespace"]),
    ("M13_validator_not_called_in_main", T,
     "    _validate_routing_key_source_args(args)\n",
     "    pass\n",
     ["test_main_calls_the_validator_right_after_the_anchor_validator_and_before_the_model"]),
    ("M14_validator_returns_early_for_every_mode", T,
     '    if src == "residual":\n        return\n',
     "    if True:\n        return\n",
     ["test_validator_refuses_conflicts"]),
    ("M15_packed_residual_handled_as_residual", M,
     '        if self.routing_key_source != "residual":\n            if not use_cached:\n',
     '        if self.routing_key_source == "packed_dense":\n            if not use_cached:\n',
     ["test_packed_residual_equals_residual_on_the_value_half"]),
]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run_tests(sb):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update({"CUDA_VISIBLE_DEVICES": "", "GDNA_NUM_SEMANTIC_PARTS": "5"})
    p = subprocess.run([PY, "-m", "pytest", "-q", "-rf", "-p", "no:cacheprovider", TEST], cwd=sb, env=env,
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
