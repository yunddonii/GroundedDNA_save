"""(2026-12-01, user rule: baselines are compared only under the SAME evaluation) Run an existing validation-level comparison
script unchanged, with ONE substitution: dna_utils.batch_project_to_valid (default DP tie order) is replaced by the global-first
projection that produced OUR final codes (stageRA/slot_aware_projection.gf_batch_project_to_valid; same constraints GC .40-.60,
max run 3, same minimum number of edited bases). Baseline 15-base codes therefore go through the identical projection function
as ours. The wrapper counts the calls and refuses success if the substitute never ran.
Usage: gf_wrap.py SIDE.json SCRIPT.py [script args...]   (SIDE.json refuses to overwrite)"""
import json, os, runpy, sys, time
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, os.path.join(TD, "stageRA"))
import dna_utils, dna_utils.bio_constraints as BC  # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402
side, script, rest = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3:]
assert not os.path.exists(side), side
CALLS = {"n": 0, "rows": 0, "changed_vs_dp": 0}
_dp = BC.batch_project_to_valid


def gf(codes, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False, allow_projection_failures=False):
    r = gf_batch_project_to_valid(codes, gc_min_frac, gc_max_frac, max_run, progress=False, allow_projection_failures=allow_projection_failures)
    d = _dp(codes, gc_min_frac, gc_max_frac, max_run, progress=False, allow_projection_failures=allow_projection_failures)
    CALLS["n"] += 1; CALLS["rows"] += int(len(r["projected_codes"]))
    CALLS["changed_vs_dp"] += int((r["projected_codes"] != d["projected_codes"]).any(1).sum())
    return r


BC.batch_project_to_valid = gf; dna_utils.batch_project_to_valid = gf
sys.argv = [script] + rest; sys.path.insert(0, os.path.dirname(script)); t0 = time.time(); rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
rec = {"script": script, "args": rest, "rc": rc, "policy": GLOBAL_FIRST_POLICY, "calls": CALLS, "seconds": round(time.time() - t0, 1)}
json.dump(rec, open(side, "x"), indent=1); print("[gf_wrap]", json.dumps(rec))
if rc == 0 and CALLS["n"] == 0:
    print("[gf_wrap] the substitute was never called -> fail", file=sys.stderr); sys.exit(5)
sys.exit(rc)
