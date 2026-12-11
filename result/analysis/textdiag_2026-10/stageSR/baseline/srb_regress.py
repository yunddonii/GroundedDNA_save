"""SRB-s42 regression (a separate run from any model extraction): re-score the EXISTING CURRENT s42 COCO code file with the
SRB A-layer path and compare with the existing SR score. Fixed scope (22:51 §4): ONE reference pair, version-fixed --
score_attempt2_20261125/coco_all_vs_CURRENT_s42.json (sha256 recorded in score_attempt2_20261125_SHA256.txt) and its
_perquery.npz (sha256 NEWLY OBSERVED 2026-11-25, pinned here; there is no earlier record of it) -- and the one CURRENT
s42 code file (sha256 f44f7eb0...). Before computing: every file is read once and hash-checked on the bytes used; the
reference json must be coco, must name this code sha as CURRENT_s42's input, its model set must equal the per-query
file's model set, and the per-query arrays must reproduce the json's means / supports (pair identity).
Compared: every A-layer value / _n / NA, coverage, n_query / n_gallery, and the EXACT required per-query key set
{A/<axis>/ap for every legacy axis} + {A/graded/ndcg10,100,1000} (length, NA mask, values). A missing or extra required
key is a FAIL. Explicitly not compared: A/<axis>/p10, A/<axis>/p100 (never stored by the legacy run) and non-scientific
metadata (timestamps, paths, hashes). max_abs_diff_scalars / max_abs_diff_arrays name their scope.
Usage: srb_regress.py --out OUT.json
"""
import argparse
import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402
import srb_score as S  # noqa: E402
import sr_axes as AX  # noqa: E402
import sr_score as SC  # noqa: E402

NAME = "CURRENT_s42"
REF_DIR = os.path.join(C.PROD_SR, "out", "score_attempt2_20261125")
REF_JSON = os.path.join(REF_DIR, "coco_all_vs_CURRENT_s42.json")
REF_JSON_SHA = "60189625e3407481790a92c2509877fa23fa4bd7273d999c3b35c25eeef165d1"   # = the 11-25 output record
REF_RECORD = os.path.join(C.PROD_SR, "out", "score_attempt2_20261125_SHA256.txt")
REF_PERQ = os.path.join(REF_DIR, "coco_all_vs_CURRENT_s42_perquery.npz")
REF_PERQ_SHA = "52934f54de8adf3bd8f127950f695394f539cb252e5b95a50fb1725ba2c7697d"   # newly observed 2026-11-25
CODES = os.path.join(C.PROD_SR, "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz")
CODES_SHA = "f44f7eb00acfeb600e9d68bce7c58fcba9f289e15dfa9c1f2db42bf4591cdd98"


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


def required_keys(name, ref_model):
    axes = [k for k in ref_model["A"] if k != "graded"]
    return {f"{name}::A/{ax}/ap" for ax in axes} | {f"{name}::A/graded/ndcg{k}" for k in SC.NDCG_KS}


def load_reference(json_path, json_sha, perq_path, perq_sha, record_path, codes_path, codes_sha, name=NAME):
    """Read every file once, check its sha256 on those bytes, and check the json / per-query pair identity."""
    rec_lines = open(C.guard_path(record_path, "reference record")).read().split("\n")
    if f"{json_sha}  {os.path.basename(json_path)}" not in rec_lines:
        raise C.SRBError("the reference json is not listed with this sha256 in the output record")
    if os.path.realpath(perq_path) != os.path.realpath(os.path.splitext(json_path)[0] + "_perquery.npz"):
        raise C.SRBError("the per-query file is not the json's own _perquery.npz")
    ref = json.loads(C.read_checked(json_path, json_sha, "reference json"))
    perq = dict(np.load(io.BytesIO(C.read_checked(perq_path, perq_sha, "reference per-query npz"))))
    z = dict(np.load(io.BytesIO(C.read_checked(codes_path, codes_sha, "CURRENT code file"))))
    if ref.get("dataset") != "coco":
        raise C.SRBError(f"reference dataset {ref.get('dataset')!r} != coco")
    if (ref.get("inputs", {}).get(name) or {}).get("sha256") != codes_sha:
        raise C.SRBError(f"reference json does not name code sha {codes_sha} as {name}'s input")
    if set(ref.get("models", {})) != {k.split("::", 1)[0] for k in perq}:
        raise C.SRBError("reference json and per-query file hold different model sets (mixed pair)")
    model = ref["models"][name]
    for k in required_keys(name, model):
        if k not in perq:
            raise C.SRBError(f"reference per-query file lacks required {k}")
        arr = np.asarray(perq[k], np.float64)
        part = k.split("::", 1)[1].split("/")
        blk = model["A"][part[1]]
        val, n = (blk[part[2]], blk[part[2] + "_n"])
        v = arr[~np.isnan(arr)]
        if int(v.size) != n or (n and float(np.mean(v)) != val):
            raise C.SRBError(f"per-query {k} does not reproduce the json value / support (pair identity)")
    return ref, perq, z


def regress(ds, axes, name, z, ref_model, ref_perq):
    res, perq = S.score_inputs(ds, axes, {name: z})
    new = json.loads(json.dumps(res[name]))   # compare in the stored form (JSON: int dict keys become strings)
    diffs, maxd = [], [0.0]
    compare_blocks(new["A"], ref_model["A"], "A/", diffs, maxd)
    compare_blocks(new["coverage"], ref_model["coverage"], "coverage/", diffs, maxd)
    for k in ("n_query", "n_gallery"):
        if new[k] != ref_model[k]:
            diffs.append(f"{k}: {new[k]} != {ref_model[k]}")
    req = required_keys(name, ref_model)
    have = {k for k in ref_perq if k.startswith(f"{name}::A/")}
    for k in sorted(req - have):
        diffs.append(f"perquery {k}: required key missing from the reference")
    for k in sorted(have - req):
        diffs.append(f"perquery {k}: unexpected key in the reference")
    maxa = 0.0
    compared = 0
    for rk in sorted(req & have):
        k = rk.split("::", 1)[1]
        if k not in perq[name]:
            diffs.append(f"perquery {k}: not produced by the SRB path")
            continue
        a = np.asarray([np.nan if x is None else x for x in perq[name][k]], dtype=np.float64)
        b = np.asarray(ref_perq[rk], dtype=np.float64)
        compared += 1
        if a.shape != b.shape:
            diffs.append(f"perquery {k}: length {a.shape} != {b.shape}")
            continue
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            diffs.append(f"perquery {k}: NA mask differs")
            maxa = math.inf
            continue
        m = ~np.isnan(a)
        d = float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0
        maxa = max(maxa, d)
        if d != 0.0:
            diffs.append(f"perquery {k}: values differ (max {d})")
    return {"pass": not diffs and compared == len(req) and compared > 0, "n_differences": len(diffs),
            "differences": diffs[:50], "max_abs_diff_scalars": maxd[0], "max_abs_diff_arrays": maxa,
            "perquery_required": len(req), "perquery_arrays_compared": compared,
            "not_compared": "A/<axis>/p10 and A/<axis>/p100 (never stored by the legacy run); timestamps, paths, hashes"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    deps = C.production_modules()                    # before anything is read
    if os.path.exists(a.out):
        raise C.SRBError(f"{a.out} exists")
    ref, ref_perq, z = load_reference(REF_JSON, REF_JSON_SHA, REF_PERQ, REF_PERQ_SHA, REF_RECORD, CODES, CODES_SHA)
    axes = AX.build_axes("coco")
    out = regress("coco", axes, NAME, z, ref["models"][NAME], ref_perq)
    out["inputs"] = {"codes": {"path": CODES, "sha256": CODES_SHA},
                     "ref_json": {"path": REF_JSON, "sha256": REF_JSON_SHA, "status": "matches the output record"},
                     "ref_perquery": {"path": REF_PERQ, "sha256": REF_PERQ_SHA, "status": "newly observed 2026-11-25"}}
    out["dependencies"] = deps
    out["tool_sha256"] = {"srb_regress": C.sha(os.path.abspath(__file__)), "srb_score": C.sha(S.__file__)}
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: out[k] for k in ("pass", "n_differences", "max_abs_diff_scalars", "max_abs_diff_arrays",
                                          "perquery_required", "perquery_arrays_compared")}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
