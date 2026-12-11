"""Mutant battery for addendum PDS (2026-10-29; copy of mutants_sot.py with this addendum's mutants), run ONLY in a sandbox tree (argv[1]);
each mutant disables one whole part of what tests/test_plan_detach_with_selective_distill.py pins, and that test file must fail (killed).
Files are restored and their sha256 re-checked after every mutant. Writes a JSON report to argv[2]. Test (2) (forward values unchanged) is an
equality guard that no disabling mutant can break (removing the detach leaves the values equal by design); it is reported as such."""
import hashlib, json, os, re, subprocess, sys

T, OUT = sys.argv[1], sys.argv[2]
assert "/scratchpad/" in T and not T.startswith("/home/yschoi/gdna_textdiag"), T
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TF = "tests/test_plan_detach_with_selective_distill.py"
M = [
    ("model_pool_detach_removed", "model_siglip2.py",
     "            _P_pool = local_routing_matrix.detach() if self.routing_plan_detach_pool else local_routing_matrix",
     "            _P_pool = local_routing_matrix"),
    ("loss_selection_disabled", "loss_siglip2.py",
     "                if self.plan_distill_select == \"kl_lowest\":\n                    # (2026-10-22, addendum Z: D3)",
     "                if False:\n                    # (2026-10-22, addendum Z: D3)"),
    ("validator_pdt_wasserstein_check_forced", "train_siglip2.py",
     "        if float(getattr(args, \"lambda_wasserstein\", 0.0) or 0.0) <= 0.0:\n            pdt.append(",
     "        if True:\n            pdt.append("),
    ("validator_kl_lowest_requirement_forced", "train_siglip2.py",
     "        if mode != \"anchors\" or lam <= 0.0:\n            problems.append(\"--plan_distill_select kl_lowest requires",
     "        if True:\n            problems.append(\"--plan_distill_select kl_lowest requires"),
]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
files = sorted({f for _, f, _, _ in M}); before = {f: sha(os.path.join(T, f)) for f in files}
rep = []
for name, f, old, new in M:
    p = os.path.join(T, f); s = open(p).read(); n = s.count(old)
    assert n == 1, (name, n)
    open(p, "w").write(s.replace(old, new))
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", TF], cwd=T,
                           capture_output=True, text=True, timeout=900, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"})
        failed = sorted(set(re.findall(r"FAILED tests/test_plan_detach_with_selective_distill.py::(\S+)", r.stdout)))
        summary = (r.stdout.strip().splitlines() or [""])[-1]
        rep.append(dict(mutant=name, rc=r.returncode, killed=r.returncode == 1 and bool(failed), failed=failed, summary=summary))
    finally:
        open(p, "w").write(s)
    assert sha(p) == before[f], ("restore failed", name)
    print(f"{name}: rc {rep[-1]['rc']} killed {rep[-1]['killed']} ({len(rep[-1]['failed'])} failed) {rep[-1]['summary']}", flush=True)
assert all(sha(os.path.join(T, f)) == before[f] for f in files)
json.dump(dict(tree=T, n=len(rep), killed=sum(x["killed"] for x in rep), mutants=rep), open(OUT, "w"), indent=1)
print(f"killed {sum(x['killed'] for x in rep)} of {len(rep)}")
