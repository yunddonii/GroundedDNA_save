"""Mutant battery for addendum SOT, run ONLY in a sandbox tree (argv[1]); each mutant disables one whole part of the change, the test file
must fail (killed). Files are restored and their sha256 re-checked after every mutant. Writes a JSON report to argv[2]."""
import hashlib, json, os, re, subprocess, sys

T, OUT = sys.argv[1], sys.argv[2]
assert "/scratchpad/" in T and not T.startswith("/home/yschoi/gdna_textdiag"), T
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
M = [
    ("router_no_replacement", "models/semantic_router.py",
     "            P, _, _, sparse_ot_resid = sparse_uot_plan(", "            _P_unused, _, _, sparse_ot_resid = sparse_uot_plan("),
    ("router_uses_unbiased_cost", "models/semantic_router.py",
     "                kernel_cost, a, b, float(sparse_ot_gamma), uot_lambda_a, uot_lambda_b,", "                cost, a, b, float(sparse_ot_gamma), uot_lambda_a, uot_lambda_b,"),
    ("router_premask_also_sparse", "models/semantic_router.py",
     "            )                                                                  # [B, N, M], exact zeros\n",
     "            )                                                                  # [B, N, M], exact zeros\n            P_premask = P\n"),
    ("router_refusal_removed", "models/semantic_router.py",
     "            if _bad or uot_lambda_b is None or not float(sparse_ot_gamma) > 0.0:", "            if False:"),
    ("model_no_gamma", "model_siglip2.py",
     "                router_kwargs[\"sparse_ot_gamma\"] = self.routing_sparse_ot_gamma_per_eps * float(_eps_g)", "                pass"),
    ("model_gamma_not_scaled", "model_siglip2.py",
     "self.routing_sparse_ot_gamma_per_eps * float(_eps_g)", "self.routing_sparse_ot_gamma_per_eps * 1.0"),
    ("student_keeps_gamma", "model_siglip2.py",
     "            _kw.pop(\"sparse_ot_gamma\", None)        # (addendum SOT) the student reads the entropic premask only\n", ""),
    ("ground_keeps_gamma", "model_siglip2.py",
     "                _gkw.pop(\"sparse_ot_gamma\", None)   # (addendum SOT) premask only\n", ""),
    ("validator_topp_check_removed", "train_siglip2.py",
     "        if bool(getattr(args, \"routing_adaptive_topp\", False)) and not bool(getattr(args, \"no_routing_adaptive_topp\", False)):\n"
     "            sot.append(", "        if False:\n            sot.append("),
    ("validator_gamma_eps_check_removed", "train_siglip2.py",
     "        if float(_sot) > 0.0 and float(_sot) * _eps_min < 1.0:", "        if False:"),
    ("validator_lambda_b_check_removed", "train_siglip2.py",
     "        if getattr(args, \"sinkhorn_lambda_b\", None) is None:\n            sot.append(", "        if False:\n            sot.append("),
    ("validator_refuses_old_flag_alone", "train_siglip2.py",
     "    _sot = getattr(args, \"routing_sparse_ot_gamma_per_eps\", None)\n    if _sot is not None:\n",
     "    _sot = getattr(args, \"routing_sparse_ot_gamma_per_eps\", None)\n"
     "    if _sot is None and bool(getattr(args, \"no_routing_adaptive_topp\", False)):\n        raise ValueError(\"x\")\n    if _sot is not None:\n"),
    ("solver_outer_step_detached", "models/sparse_ot.py",
     "    g1 = g + torch.linalg.solve(-(H - 1e-12 * eye), grad.unsqueeze(-1)).squeeze(-1)",
     "    g1 = (g + torch.linalg.solve(-(H - 1e-12 * eye), grad.unsqueeze(-1)).squeeze(-1)).detach()"),
    ("solver_row_step_detached", "models/sparse_ot.py",
     "    hv, dh = _h(x, G, a, lam, gamma)\n    return x - hv / dh.clamp_min(1e-12)",
     "    return x"),
]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
files = sorted({f for _, f, _, _ in M}); before = {f: sha(os.path.join(T, f)) for f in files}
rep = []
for name, f, old, new in M:
    p = os.path.join(T, f); s = open(p).read(); n = s.count(old)
    assert n == 1, (name, n)
    open(p, "w").write(s.replace(old, new))
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_routing_sparse_ot.py"], cwd=T,
                           capture_output=True, text=True, timeout=900, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"})
        failed = sorted(set(re.findall(r"FAILED tests/test_routing_sparse_ot.py::(\S+)", r.stdout)))
        summary = (r.stdout.strip().splitlines() or [""])[-1]
        rep.append(dict(mutant=name, rc=r.returncode, killed=r.returncode == 1 and bool(failed), failed=failed, summary=summary))
    finally:
        open(p, "w").write(s)
    assert sha(p) == before[f], ("restore failed", name)
    print(f"{name}: rc {rep[-1]['rc']} killed {rep[-1]['killed']} ({len(rep[-1]['failed'])} failed) {rep[-1]['summary']}", flush=True)
assert all(sha(os.path.join(T, f)) == before[f] for f in files)
json.dump(dict(tree=T, n=len(rep), killed=sum(x["killed"] for x in rep), mutants=rep), open(OUT, "w"), indent=1)
print(f"killed {sum(x['killed'] for x in rep)} of {len(rep)}")
