"""Addendum PB decision (user, 2026-10-30): our model's DNA is the GLOBAL-FIRST projection (stageRA/slot_aware_projection.py r1; policy string
GLOBAL_FIRST_POLICY). This wrapper runs the UNCHANGED score_test_codes.py with dna_utils.batch_project_to_valid replaced by the drop-in
gf_batch_project_to_valid (the evaluator imports that name from dna_utils at call time), and fails if the replacement never ran.

r1 (2026-10-30, external review item 2): the evaluator writes every policy to the same per-run file <codes_dir>/<run>/
evaluation_siglip2_base_bioproj.json with no policy field. This wrapper therefore (a) refuses to start if that generic file exists for any
requested run (rename it with its policy first), (b) after scoring renames it to evaluation_siglip2_base_bioproj__globalfirst_v1.json with
projection_policy added, and (c) adds projection_policy to the aggregate --out file. Usage: identical to score_test_codes.py.
"""
import json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageRA"))
import dna_utils                                                                # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402
assert dna_utils.__file__.startswith(WT + "/"), dna_utils.__file__
GENERIC = "evaluation_siglip2_base_bioproj.json"; TAGGED = "evaluation_siglip2_base_bioproj__globalfirst_v1.json"
argv = sys.argv[1:]
codes_dir = argv[argv.index("--codes_dir") + 1]; out = argv[argv.index("--out") + 1]
runs = argv[argv.index("--runs") + 1:]; runs = runs[:next((i for i, x in enumerate(runs) if x.startswith("--")), len(runs))]
rdirs = [os.path.join(codes_dir, os.path.basename(os.path.dirname(os.path.dirname(d.rstrip("/")))) + "__" + os.path.basename(d.rstrip("/"))) for d in runs]
clash = [d for d in rdirs if os.path.exists(os.path.join(d, GENERIC))]
if clash:
    raise SystemExit(f"refusing: an untagged {GENERIC} exists in {clash[:2]}...; rename it with its projection policy first")
N = {"calls": 0, "rows": 0}


def _gf(codes, *a, **k):
    N["calls"] += 1; N["rows"] += len(codes)
    return gf_batch_project_to_valid(codes, *a, **{x: v for x, v in k.items() if x in ("gc_min_frac", "gc_max_frac", "max_run", "allow_projection_failures")})


dna_utils.batch_project_to_valid = _gf
sys.argv = [os.path.join(HERE, "score_test_codes.py")] + argv
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
print(f"[gf] global-first projection calls {N['calls']}, rows {N['rows']}", flush=True)
if N["calls"] == 0:
    print("[gf] the replacement never ran", flush=True); sys.exit(3)
for d in rdirs:
    g = json.load(open(os.path.join(d, GENERIC))); g["projection_policy"] = GLOBAL_FIRST_POLICY
    json.dump(g, open(os.path.join(d, TAGGED), "w"), indent=1, default=str); os.remove(os.path.join(d, GENERIC))
agg = json.load(open(out)); agg["projection_policy"] = GLOBAL_FIRST_POLICY
for r in agg.get("runs", []):
    r["projection_policy"] = GLOBAL_FIRST_POLICY
json.dump(agg, open(out, "w"), indent=1, default=str)
print(f"[gf] per-run files tagged: {len(rdirs)} -> {TAGGED}; aggregate tagged: {out}", flush=True)
