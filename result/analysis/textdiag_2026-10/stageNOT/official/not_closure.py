"""(2026-12-03, NOT official stage) Import closure of the tools run_not_official.sh starts, as it starts them (cwd /, PYTHONPATH unset,
-B, -I or not, script dir first when not -I; adapted from stageROT/official/rot_closure.py). The probe loads the tool as a module (main
guard keeps main() from running), runs the tool's own loader calls that main() would make (not_encode.load_trainer, not_score.load_scorer
-- which also runs the scorer identity gate on the real files --, not_features' backend imports dense_clip / build_s1_cache), then imports
every absolute name found in an import statement inside a function of any loaded project file, until no new project file appears.
Every loaded file outside the conda env (and outside /tmp) is listed.
  not_closure.py build OUT_PINS.txt OUT_CLOSURE.json    write PINS_NOT.txt ("sha256  path", sha256sum -c format) = the union + the
                                                        explicit files below (refuses to overwrite)
  not_closure.py check PINS.txt OUT_CLOSURE.json        re-trace; PASS iff every traced file is pinned with its current sha (exit 1)
"""
import hashlib
import json
import os
import subprocess
import sys

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
HERE = os.path.dirname(os.path.abspath(__file__))
ENV = "/home/yschoi/.conda/envs/dna_hashing"
APPLY_GF = "/home/yschoi/gdna_native_dev/native/apply_gf.py"
TOOLS = [  # (path, isolated, extra code run after the module is loaded as `m`)
    (HERE + "/not_official_verify.py", True, ""),
    (HERE + "/not_features.py", False, "import dense_clip, build_s1_cache"),
    # load_trainer / load_scorer load their module BY PATH (spec_from_file_location, not registered in sys.modules): the probe registers
    # the returned module so that its file is listed and its in-function imports are followed (else the trainer / terminal_compare.py
    # would be missing from the closure).
    (HERE + "/not_encode.py", False, "sys.modules['not_closure_trainer'] = m.load_trainer(); import torch; "
                                     "from baseline.base_model import CachedFeatureDataset; from baseline.native_dna import extract_native_codes"),
    (APPLY_GF, False, ""),
    (HERE + "/not_score.py", False, "sys.modules['not_closure_tc'] = m.load_scorer()[0]"),
    (HERE + "/not_table.py", False, ""),
]
EXPLICIT = [HERE + "/not_closure.py", HERE + "/not_official_verify.py", HERE + "/not_features.py", HERE + "/not_encode.py",
            HERE + "/not_score.py", HERE + "/not_table.py", APPLY_GF]
PROBE = r'''
import ast, importlib, importlib.util, json, os, sys
p, iso, extra = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
ENV = "/home/yschoi/.conda/envs/dna_hashing"
if not iso:
    sys.path.insert(0, os.path.dirname(os.path.abspath(p)))
spec = importlib.util.spec_from_file_location("not_probe", p); m = importlib.util.module_from_spec(spec); sys.modules["not_probe"] = m
spec.loader.exec_module(m)
exec(extra)
tried, failed = set(), []
def proj():
    return sorted({os.path.realpath(f) for f in (getattr(x, "__file__", None) for x in list(sys.modules.values()))
                   if f and not os.path.realpath(f).startswith(ENV + "/") and os.path.isfile(f)})
while True:
    names = set()
    for f in proj():
        if not f.endswith(".py"):
            continue
        for fn in ast.walk(ast.parse(open(f).read(), f)):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Import):
                        names |= {a.name for a in n.names}
                    elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                        names.add(n.module)
    new = names - tried
    if not new:
        break
    for nm in sorted(new):
        tried.add(nm)
        try:
            importlib.import_module(nm)
        except Exception as ex:
            failed.append([nm, type(ex).__name__])
print("CLOSURE_JSON " + json.dumps({"files": proj(), "failed_inner": failed}))
'''


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def trace():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "GDNA_NATIVE_DNA_BASES": "15"}
    env.pop("PYTHONPATH", None)
    rec = {"tools": [], "pass": True}; union = set()
    for path, iso, extra in TOOLS:
        cmd = [PY, "-B"] + (["-I"] if iso else []) + ["-c", PROBE, path, "1" if iso else "0", extra]
        r = subprocess.run(cmd, cwd="/", env=env, capture_output=True, text=True, timeout=900)
        line = [x for x in r.stdout.splitlines() if x.startswith("CLOSURE_JSON ")]
        t = {"tool": path, "isolated": iso, "extra": extra, "rc": r.returncode}
        if r.returncode != 0 or len(line) != 1:
            t.update(ok=False, stderr_tail=r.stderr.strip().splitlines()[-5:]); rec["pass"] = False
        else:
            d = json.loads(line[0][len("CLOSURE_JSON "):]); fs = sorted(set(d["files"]) | {os.path.realpath(path)})
            fs = [f for f in fs if not f.startswith("/tmp/")]
            t.update(ok=True, n_files=len(fs), failed_inner=d["failed_inner"],
                     foreign=[f for f in fs if f.startswith(("/home/yschoi/GroundedDNA/", "/home/yschoi/gdna_ndb_dev/", "/data/"))])
            if t["foreign"]:
                rec["pass"] = False
            union |= set(fs)
        rec["tools"].append(t)
    rec["files"] = sorted(union | {os.path.realpath(p) for p in EXPLICIT}); rec["n_files"] = len(rec["files"])
    return rec


def main():
    mode, pins, out = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.path.exists(out) or (mode == "build" and os.path.exists(pins)):
        sys.exit("output exists")
    rec = trace()
    if mode == "build":
        if not rec["pass"]:
            print(json.dumps(rec["tools"], indent=1)); sys.exit("closure trace failed; no PIN written")
        with open(pins, "x") as f:
            f.write("".join(f"{sha(p)}  {p}\n" for p in rec["files"]))
        rec["pins"] = {"path": pins, "sha256": sha(pins)}
    else:
        pinned = {}
        for line in open(pins):
            h, p = line.rstrip("\n").split("  ", 1); pinned[p] = h
        rec["unpinned"] = [p for p in rec["files"] if p not in pinned]
        rec["changed"] = [p for p in rec["files"] if p in pinned and sha(p) != pinned[p]]
        rec["pass"] = rec["pass"] and not rec["unpinned"] and not rec["changed"]
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    for t in rec["tools"]:
        print(os.path.basename(t["tool"]), "rc", t["rc"], "ok", t.get("ok"), "files", t.get("n_files"), "foreign", t.get("foreign"),
              "failed_inner", len(t.get("failed_inner", [])))
    print("PASS" if rec["pass"] else "FAIL", "files", rec["n_files"], "unpinned", rec.get("unpinned"), "changed", rec.get("changed"))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
