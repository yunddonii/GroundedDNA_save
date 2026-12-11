"""(2026-11-30, T2CT scoring package) static import closure of the tool processes run_t2score.sh starts (all but the extraction, whose
imported files are recorded per entry in its sidecar and gated by t2sr_check verify). For each tool: a fresh process with the runner's
flags (-I or not), cwd and environment imports the file as a module (its main guard keeps main() from running; no model is built and no
checkpoint, cache or data is read), then lists every loaded module file outside the Python environment. Each such file must be in
PINS_T2SCORE.txt with the same sha. Also lists, for every listed project file, imports written inside functions (an AST scan), which a
module import does not load; those are reported for review, and each one that names a project file is checked against the PIN too.
Usage: t2score_tool_closure.py PINS_T2SCORE.txt OUT.json   (refuses to overwrite)"""
import ast
import hashlib
import json
import os
import subprocess
import sys

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
ENVROOT = "/home/yschoi/.conda/envs/dna_hashing"
# (tool path relative to TD, runner flag -I?) as run_t2score.sh starts them (cwd = TD)
TOOLS = [("stageT2CT/score/t2sr_check.py", True), ("stageSR/sr_score.py", False), ("stageSR/sr_score.py", True),
         ("stageT2CT/score/t2_near.py", True), ("stageT2CT/score/t2_table.py", True), ("stageT2CT/score/t2_verdict.py", True),
         ("stageRA/collision_decomp.py", False), ("stageV7/u2_usage.py", False), ("stageTCX/score/tcx_output_cap.py", True)]
PROBE = r'''
import importlib.util, json, os, sys
p = sys.argv[1]
if sys.argv[2] == "0":
    sys.path.insert(0, os.path.dirname(os.path.abspath(p)))   # a plain "python file.py" puts the script directory first
spec = importlib.util.spec_from_file_location("t2score_closure_probe", p)
m = importlib.util.module_from_spec(spec)
sys.modules["t2score_closure_probe"] = m
spec.loader.exec_module(m)
files = sorted({os.path.realpath(f) for f in (getattr(x, "__file__", None) for x in list(sys.modules.values())) if f})
print("CLOSURE_JSON " + json.dumps(files))
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inner_imports(path):
    """imports written inside a function or method body (module-level and class-level imports excluded)"""
    out = []
    tree = ast.parse(open(path).read(), path)
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                if isinstance(n, ast.Import):
                    out += [(fn.name, a.name, n.lineno) for a in n.names]
                elif isinstance(n, ast.ImportFrom):
                    out.append((fn.name, ("." * n.level) + (n.module or ""), n.lineno))
    return sorted(set(out))


def main():
    pins_p, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    pins = {}
    for ln in open(pins_p):
        h, p = ln.rstrip("\n").split("  ", 1)
        pins[os.path.realpath(p)] = h
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8"}
    env.pop("PYTHONPATH", None)
    env.pop("POSTBIO_DUMP", None)
    rec = {"pins": [pins_p, sha(pins_p)], "tools": [], "pass": True}
    project = set()
    for rel, iso in TOOLS:
        path = os.path.join(TD, rel)
        cmd = [PY] + (["-I"] if iso else []) + ["-c", PROBE, path, "1" if iso else "0"]
        r = subprocess.run(cmd, cwd=TD, env=env, capture_output=True, text=True, timeout=600)
        line = [x for x in r.stdout.splitlines() if x.startswith("CLOSURE_JSON ")]
        t = {"tool": rel, "isolated": iso, "rc": r.returncode, "tool_sha256": sha(path)}
        if r.returncode != 0 or len(line) != 1:
            t.update(ok=False, stderr_tail=r.stderr.strip().splitlines()[-5:])
            rec["pass"] = False
            rec["tools"].append(t)
            continue
        files = [f for f in json.loads(line[0][len("CLOSURE_JSON "):]) if not f.startswith(ENVROOT + os.sep) and os.path.isfile(f)]
        files = sorted(set(files) | {os.path.realpath(path)})
        bad = [f for f in files if pins.get(f) != sha(f)]
        t.update(n_project_files=len(files), files=files, unpinned_or_changed=bad, ok=not bad)
        rec["pass"] &= not bad
        project |= set(files)
        rec["tools"].append(t)
    rec["inner_imports"] = {f: inner_imports(f) for f in sorted(project) if f.endswith(".py")}
    rec["inner_imports"] = {f: v for f, v in rec["inner_imports"].items() if v}
    rec["n_project_files_union"] = len(project)
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    for t in rec["tools"]:
        print(f"{t['tool']:40s} -I={t['isolated']!s:5s} rc={t['rc']} files={t.get('n_project_files')} ok={t['ok']} "
              f"bad={t.get('unpinned_or_changed', t.get('stderr_tail'))}")
    print(f"PASS={rec['pass']} union={len(project)} files with in-function imports={len(rec['inner_imports'])}")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
