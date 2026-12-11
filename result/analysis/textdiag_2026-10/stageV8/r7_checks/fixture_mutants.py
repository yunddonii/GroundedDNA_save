"""(2026-11-23) positive controls of fixture_checkers.py and of the log-mean test: each mutant must make its fixture fail. In-memory
mutants of the stage checkers (no file of the stage is written); the trainer mutant runs on a scratch copy given as argv[1]."""
import os, re, subprocess, sys
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FX = os.path.join(O, "r7_checks", "fixture_checkers.py")
PY = sys.executable
MUT = {"finite test removed from fin>0 (inf passes)": ("compare_step", "return math.isfinite(v) and v > 0.0", "return v > 0.0"),
       "SDC gates back to the old >0 op": ("compare_step", '[(c, "fin>0") for c in', '[(c, ">0") for c in'),
       "status check bypassed": ("check_step", "if need_status and not os.path.isfile(status_path(arm, runs)):", "if False:"),
       "R7 arms looked up in the old /data directory": ("check_step", "return os.path.join(runs or (RUNS_R7 if arm in R7 else RUNS)", "return os.path.join(runs or (RUNS)")}
res = {}
for name, (mod, a, b) in MUT.items():
    src = open(os.path.join(O, mod + ".py")).read(); assert src.count(a) == 1, (name, src.count(a))
    code = f'''
import sys, os, types, importlib.machinery, importlib.util
O = {O!r}; sys.path.insert(0, O)
real = importlib.machinery.SourceFileLoader.exec_module
def patched(self, module):
    if os.path.basename(self.path) == {mod + ".py"!r}:
        src = open(self.path).read().replace({a!r}, {b!r})
        exec(compile(src, self.path, "exec"), module.__dict__)
    else:
        real(self, module)
importlib.machinery.SourceFileLoader.exec_module = patched
sys.argv = [{FX!r}]
exec(compile(open({FX!r}).read(), {FX!r}, "exec"), {{"__name__": "__main__", "__file__": {FX!r}}})
'''
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = re.findall(r"^\[FAIL\] (.*)$", r.stdout, re.M)
    res[name] = (r.returncode, len(failed), failed[:2])
    print(f"{'DETECTED' if r.returncode == 1 and failed else 'SURVIVED'} | {name} | rc {r.returncode} | {len(failed)} failing e.g. {failed[:1]}")
tree = sys.argv[1]; assert "/scratchpad/" in os.path.realpath(tree)
p = os.path.join(tree, "train_siglip2.py"); s = open(p).read(); a = '    return key in _R7_DIAG_KEYS or key.startswith("routing_pool_")'; assert s.count(a) == 1
try:
    open(p, "w").write(s.replace(a, "    return False"))
    env = dict(os.environ, GDNA_NUM_SEMANTIC_PARTS="5", CUDA_VISIBLE_DEVICES=""); env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "tests/test_slot_recon.py", "-q", "-p", "no:cacheprovider", f"--basetemp={os.path.dirname(tree)}/pt2"], cwd=tree, env=env, capture_output=True, text=True)
finally:
    open(p, "w").write(s)
f = re.findall(r"^FAILED (\S+)", r.stdout, re.M)
print(f"{'DETECTED' if r.returncode == 1 and f else 'SURVIVED'} | R7 diagnostics divided by N again (trainer) | rc {r.returncode} | {[x.split('::')[-1] for x in f]}")
ok = all(v[0] == 1 and v[1] > 0 for v in res.values()) and r.returncode == 1 and bool(f)
sys.exit(0 if ok else 1)
