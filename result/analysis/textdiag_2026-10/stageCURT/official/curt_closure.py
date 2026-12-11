"""(2026-12-03, CURT) copy of stageROT/official/rot_closure.py (diff diffs/curt_closure_vs_rot_closure.diff): the tool list of
run_curt_official.sh (remote_test_codes, curt_verify, curt_table, curt_interp of stageCURT/official + the unchanged stageT scorers);
extra files = score_test_codes_gf.py, this tool, curt_wiring.py and the core training sources of curt_verify.SOURCE_CORE (retained
source identity); the rest unchanged.
---- original header ----
(2026-11-30, CPDT) import closure of the tools run_cpdt_official.sh starts, as it starts them (cwd = worktree, PYTHONPATH unset,
GDNA_NUM_SEMANTIC_PARTS=5, -I or not, script dir first when not -I). The probe imports the tool as a module (main guard keeps main() from
running; score_test_codes_gf.py has no guard, so its own imports are probed instead: dna_utils + stageRA/slot_aware_projection + score_test_codes),
then repeatedly imports every absolute name found in an import statement inside a function of any loaded project file, until no new
project file appears. Every loaded file outside the conda env is listed. Usage: cpdt_closure.py OUT.json (refuses to overwrite)"""
import json, os, subprocess, sys
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"; WT = "/home/yschoi/gdna_textdiag"; TD = WT + "/result/analysis/textdiag_2026-10"
ENV = "/home/yschoi/.conda/envs/dna_hashing"
TOOLS = [("stageCURT/official/remote_test_codes.py", False, []), ("stageT/score_test_codes.py", False, []),
         ("stageRA/slot_aware_projection.py", False, ["dna_utils"]), ("stageT/terminal_compare.py", False, ["apply_bio_projection", "slot_aware_projection"]),
         ("stageCURT/official/curt_verify.py", True, []), ("stageCURT/official/curt_table.py", True, []),
         ("stageCURT/official/curt_interp.py", True, [])]
PROBE = r'''
import ast, importlib, importlib.util, json, os, sys
p, iso, extra = sys.argv[1], sys.argv[2] == "1", json.loads(sys.argv[3])
WT, ENV = "/home/yschoi/gdna_textdiag", "/home/yschoi/.conda/envs/dna_hashing"
if not iso:
    sys.path.insert(0, os.path.dirname(os.path.abspath(p)))
if "score_test_codes" in p or "slot_aware" in p or "terminal_compare" in p:   # the gf wrapper / compare path additions
    for q in (WT, WT + "/scripts", WT + "/result/analysis/textdiag_2026-10/stageRA"):
        sys.path.insert(0, q)
spec = importlib.util.spec_from_file_location("cpdt_probe", p); m = importlib.util.module_from_spec(spec); sys.modules["cpdt_probe"] = m
spec.loader.exec_module(m)
for e in extra:
    importlib.import_module(e)
tried, failed = set(), []
def proj():
    return sorted({os.path.realpath(f) for f in (getattr(x, "__file__", None) for x in list(sys.modules.values())) if f and not os.path.realpath(f).startswith(ENV + "/") and os.path.isfile(f)})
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
    before = set(proj())
    for nm in sorted(new):
        tried.add(nm)
        try:
            importlib.import_module(nm)
        except Exception as ex:
            failed.append([nm, type(ex).__name__])
    if set(proj()) == before and not (names - tried):
        break
print("CLOSURE_JSON " + json.dumps({"files": proj(), "failed_inner": failed}))
'''


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    rec = {"tools": [], "pass": True}; union = set()
    for rel, iso, extra in TOOLS:
        # -B: '-I' ignores PYTHONDONTWRITEBYTECODE (first CURT run 15:49 left package __pycache__; removed, record kept as r1)
        path = os.path.join(TD, rel); cmd = [PY, "-B"] + (["-I"] if iso else []) + ["-c", PROBE, path, "1" if iso else "0", json.dumps(extra)]
        r = subprocess.run(cmd, cwd=WT, env=env, capture_output=True, text=True, timeout=900)
        line = [x for x in r.stdout.splitlines() if x.startswith("CLOSURE_JSON ")]
        t = {"tool": rel, "isolated": iso, "rc": r.returncode}
        if r.returncode != 0 or len(line) != 1:
            t.update(ok=False, stderr_tail=r.stderr.strip().splitlines()[-5:]); rec["pass"] = False
        else:
            d = json.loads(line[0][len("CLOSURE_JSON "):]); fs = sorted(set(d["files"]) | {os.path.realpath(path)})
            t.update(ok=True, n_files=len(fs), failed_inner=d["failed_inner"]); union |= set(fs)
        rec["tools"].append(t)
    extra_files = [TD + "/stageT/score_test_codes_gf.py", TD + "/stageCURT/official/curt_closure.py", TD + "/stageCURT/official/curt_wiring.py"] + \
        [WT + "/" + f for f in ("config.py", "model_siglip2.py", "train_siglip2.py", "loss_siglip2.py", "dataloaders.py", "extraction_siglip2.py",
                                "evaluation_siglip2.py", "models/semantic_router.py")]   # the runner is bound by its own sha (it carries MAN_SHA)
    rec["files"] = sorted(f for f in union | set(extra_files) if not f.startswith("/tmp/")); rec["n_files"] = len(rec["files"])   # torch writes rpc templates to /tmp at import
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    for t in rec["tools"]:
        print(t["tool"], "rc", t["rc"], "ok", t["ok"], "files", t.get("n_files"), "failed_inner", len(t.get("failed_inner", [])))
    print("PASS" if rec["pass"] else "FAIL", "union", rec["n_files"])
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
