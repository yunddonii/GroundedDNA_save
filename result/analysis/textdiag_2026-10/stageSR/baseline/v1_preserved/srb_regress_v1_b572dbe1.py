"""SRB-s42 regression (a separate run from any model extraction): re-score the EXISTING CURRENT s42 COCO code file with the
SRB A-layer path and compare with the existing SR score (score_attempt2_20261125/coco_all_vs_CURRENT_s42.json and its
per-query npz). Compared: every A-layer metric value, its _n support, NA positions, coverage fields, n_query / n_gallery and
the per-query AP / nDCG arrays (NaN-aware). Not compared: timestamps, paths, hashes or other non-scientific metadata.
PASS = every compared value identical (exact float equality; the max absolute difference is reported as well).
Usage: srb_regress.py --codes CURRENT_s42=PATH.npz --ref_json REF.json --ref_perquery REF_perquery.npz --out OUT.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402
import srb_score as S  # noqa: E402
import sr_axes as AX  # noqa: E402


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None, None
    if isinstance(a, (list, dict, str, bool)) or isinstance(b, (list, dict, str, bool)):
        return a == b, None
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb), None
    return fa == fb, abs(fa - fb)


def compare_blocks(new, ref, prefix, diffs, maxd):
    for k in sorted(set(new) | set(ref)):
        if k not in new or k not in ref:
            diffs.append(f"{prefix}{k}: present in only one side")
            continue
        a, b = new[k], ref[k]
        if isinstance(a, dict) and isinstance(b, dict):
            compare_blocks(a, b, f"{prefix}{k}/", diffs, maxd)
            continue
        ok, d = _same(a, b)
        if d is not None:
            maxd[0] = max(maxd[0], d)
        if not ok:
            diffs.append(f"{prefix}{k}: {a!r} != {b!r}")


def regress(ds, axes, name, z, ref_model, ref_perq):
    res, perq = S.score_inputs(ds, axes, {name: z})
    new = json.loads(json.dumps(res[name]))   # compare in the stored form (JSON: int dict keys become strings)
    diffs, maxd = [], [0.0]
    compare_blocks(new["A"], ref_model["A"], "A/", diffs, maxd)
    compare_blocks(new["coverage"], ref_model["coverage"], "coverage/", diffs, maxd)
    for k in ("n_query", "n_gallery"):
        if new[k] != ref_model[k]:
            diffs.append(f"{k}: {new[k]} != {ref_model[k]}")
    n_arrays = 0
    for k, v in perq[name].items():
        rk = f"{name}::{k}"
        if rk not in ref_perq:
            continue                        # the existing run stored ap and ndcg only (p10 / p100 were not saved)
        a = np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
        b = np.asarray(ref_perq[rk], dtype=np.float64)
        n_arrays += 1
        if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)) or not np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]):
            diffs.append(f"perquery {k}: differs")
    return {"pass": not diffs and n_arrays > 0, "n_differences": len(diffs), "differences": diffs[:50],
            "max_abs_diff": maxd[0], "perquery_arrays_compared": n_arrays,
            "not_compared": "timestamps, paths, hashes, other metadata"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--ref_json", required=True)
    ap.add_argument("--ref_perquery", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise C.SRBError(f"{a.out} exists")
    name, path = a.codes.split("=", 1)
    z = dict(np.load(C.guard_path(path, "codes")))
    ref = C.load_json(a.ref_json)
    ref_perq = dict(np.load(C.guard_path(a.ref_perquery, "ref_perquery")))
    axes = AX.build_axes("coco")
    out = regress("coco", axes, name, z, ref["models"][name], ref_perq)
    out["inputs"] = {k: {"path": p, "sha256": C.sha(p)} for k, p in
                     (("codes", path), ("ref_json", a.ref_json), ("ref_perquery", a.ref_perquery))}
    out["tool_sha256"] = {"srb_regress": C.sha(os.path.abspath(__file__)), "srb_score": C.sha(S.__file__)}
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: out[k] for k in ("pass", "n_differences", "max_abs_diff", "perquery_arrays_compared")}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
