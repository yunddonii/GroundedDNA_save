"""VB2D0 D3 (2026-11-27; contract VB2D0_SCORING_PRENOTE_20261127.md 144c1653 §3.4): the relative parameter shift of the vision suffix
copies (blocks 10-11) against the verified pretrained snapshot, for VB2D0 next to VB2, with the ACCEPTED tool and definitions unchanged.
A thin wrapper: stageSR/diag3/d3/d3_shift.py (886af97b, the tool of the accepted 11-26 D3 run) is loaded from its pinned path, its sha is
checked, and ONE arm is registered: ARM_EXPECT["VB2D0"] = ARM_EXPECT["VB2"] (vision suffix on, blocks 10,11 trained, text suffix off),
ARM_PARTS["VB2D0"] = ("vision",). Everything else (rel / radial / orth_rel, aggregates, all-tensor and matrices-only, the FZ negative
control first, the block-swap control, byte checks of every checkpoint against its run's own runtime record) is d3_shift.run itself.
(Revised after supervision 9947109a D1 / D3; the draft is kept in ../draft0_preserved/.) Rows: EXACTLY the 9 fixed endpoints of the
pre-note (FZ / VB2 / VB2D0 x Flickr e009, NUS e009, COCO e044); no other epoch is read.
Reproduction gate (after the run): the 3 VB2 endpoint rows of this run must equal the stored accepted D3 rows with the same labels
(stageSR/diag3/d3/out_d3_s42/D3_shift.json; only those 3 of its rows are compared): the same checkpoint sha and the same per-tensor
values and aggregates (floats within a relative 1e-12; the exactness is reported).
Completion gate: the run's (arm, dataset, epoch) keys are exactly the 9, with no duplicate or extra; the FZ negative control ran and is
all exactly zero; the VB2 reproduction passed; the 3 VB2D0 rows exist with finite aggregates; (supervision 5ad4dfd0) every VB2D0 row's
args weight_decay parses as a finite 0.0 and every VB2 row's as 0.06. Only then complete: true.
Reading (fixed): Adam with coupled L2 (not AdamW); a parameter shift is not a function change; if the shrink remains without decay it
is not explained by the decay alone; if it disappears only that association is recorded.
Usage: vb2d0_d3.py run --manifest M --manifest_sha256 S --out DIR [--threads 8]   (DIR must not exist)"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
D3_TOOL = os.path.join(TD, "stageSR", "diag3", "d3", "d3_shift.py")
D3_TOOL_SHA = "886af97b"                      # prefix of the accepted tool (checked as a prefix of the full sha)
STORED = os.path.join(TD, "stageSR", "diag3", "d3", "out_d3_s42", "D3_shift.json")
REL_TOL = 1e-12
ENDPOINTS = {"flickr25k": 9, "nuswide": 9, "mscoco": 44}
EXPECTED_KEYS = {(a, d, e) for a in ("FZ", "VB2", "VB2D0") for d, e in ENDPOINTS.items()}
VB2_ENDPOINT_LABELS = {f"VB2/{d}/e{e:03d}" for d, e in ENDPOINTS.items()}
WD_EXPECT = {"VB2D0": 0.0, "VB2": 0.06}       # (supervision 5ad4dfd0 §2) the one changed condition, from each row's own args.txt


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_tool(path=D3_TOOL, prefix=D3_TOOL_SHA):
    if not sha(path).startswith(prefix):
        raise SystemExit(f"[vb2d0-d3] {path} is not the accepted D3 tool ({prefix})")
    spec = importlib.util.spec_from_file_location("d3_shift_pinned", path)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    D.ARM_EXPECT["VB2D0"] = dict(D.ARM_EXPECT["VB2"])
    D.ARM_PARTS["VB2D0"] = tuple(D.ARM_PARTS["VB2"])
    return D


def _close(a, b, path, out):
    """recursive comparison: ints / strings / bools / None exact; floats within REL_TOL; records the first differences."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}")
            return
        for k in a:
            _close(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > REL_TOL * max(abs(a), abs(b), 1e-300):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif type(a) is not type(b) or a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def reproduction_gate(res, stored):
    """the 3 VB2 endpoint rows of this run vs the same 3 stored accepted D3 rows. Returns (problems, n_rows, exact)."""
    S = {r["label"]: r for r in stored["rows"] if r["arm"] == "VB2" and r["label"] in VB2_ENDPOINT_LABELS}
    N = {r["label"]: r for r in res["rows"] if r["arm"] == "VB2"}
    if set(S) != VB2_ENDPOINT_LABELS:
        return [f"the stored D3 result lacks VB2 endpoint rows: {sorted(VB2_ENDPOINT_LABELS - set(S))}"], len(N), False
    probs = []
    if set(N) != VB2_ENDPOINT_LABELS:
        probs.append(f"VB2 row labels differ: run {sorted(N)[:3]} vs stored {sorted(S)[:3]}")
    exact = True
    for k in sorted(set(N) & set(S)):
        if N[k]["ckpt_sha256"] != S[k]["ckpt_sha256"]:
            probs.append(f"{k}: checkpoint sha differs from the stored D3 row")
        d = []
        _close(N[k]["parts"], S[k]["parts"], k, d)
        probs += d[:3]
        exact = exact and N[k]["parts"] == S[k]["parts"]
    return probs, len(N), exact


def _all_finite(o):
    if isinstance(o, dict):
        return all(_all_finite(v) for v in o.values())
    if isinstance(o, list):
        return all(_all_finite(v) for v in o)
    return not isinstance(o, float) or math.isfinite(o)


def wd_is(row, want):
    """the row's args weight_decay (string, as d3_shift records it) parses as a finite float equal to want."""
    v = (row.get("context") or {}).get("weight_decay")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x == want


def completion_gate(res, repro_probs):
    """the run is complete only with exactly the 9 keys, the FZ control, the VB2 reproduction and the 3 VB2D0 rows. Returns problems."""
    probs = []
    keys = [(r["arm"], r["dataset"], int(r["epoch"])) for r in res.get("rows", [])]
    if len(keys) != len(set(keys)):
        probs.append("duplicate (arm, dataset, epoch) rows")
    if set(keys) != EXPECTED_KEYS:
        probs.append(f"rows are not exactly the 9 fixed endpoints: missing {sorted(EXPECTED_KEYS - set(keys))}, extra {sorted(set(keys) - EXPECTED_KEYS)}")
    fz = (res.get("controls") or {}).get("fz_negative") or {}
    if fz.get("all_exactly_zero") is not True or sorted(fz.get("rows") or []) != sorted(f"FZ/{d}/e{e:03d}" for d, e in ENDPOINTS.items()):
        probs.append("the FZ negative control did not run on the 3 FZ endpoints")
    if repro_probs:
        probs.append("the VB2 reproduction gate failed")
    v = [r for r in res.get("rows", []) if r["arm"] == "VB2D0"]
    if len(v) != 3 or not all(r.get("parts", {}).get("vision", {}).get("aggregates") and _all_finite(r["parts"]) for r in v):
        probs.append("VB2D0 endpoint rows missing, empty or non-finite")
    for arm, want in WD_EXPECT.items():                                         # (supervision 5ad4dfd0 §2)
        rows_a = [r for r in res.get("rows", []) if r["arm"] == arm]
        bad = [r.get("label") for r in rows_a if not wd_is(r, want)]
        if len(rows_a) != 3 or bad:
            probs.append(f"{arm}: weight_decay is not {want} in every endpoint row ({len(rows_a)} rows; wrong: {bad})")
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--manifest_sha256", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--stored_sha256", required=True)
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("[vb2d0-d3] CPU only: run with CUDA_VISIBLE_DEVICES=''", file=sys.stderr)
        return 2
    if sha(STORED) != a.stored_sha256:
        print("[vb2d0-d3] the stored D3 result differs from the fixed sha", file=sys.stderr)
        return 2
    stored = json.load(open(STORED))
    D = load_tool()
    try:
        res = D.run(a.manifest, a.manifest_sha256, a.out, threads=a.threads)
    except D.D3Error as ex:
        print(f"[vb2d0-d3] refused: {ex}", file=sys.stderr)
        return 1
    probs, n, exact = reproduction_gate(res, stored)
    comp = completion_gate(res, probs)
    g = {"vb2_rows": n, "pass": not probs, "exact": exact, "rel_tol": REL_TOL, "problems": probs[:20], "stored": STORED,
         "complete": not comp, "completion_problems": comp,
         "stored_sha256": a.stored_sha256, "tool": D3_TOOL, "tool_sha256": sha(D3_TOOL),
         "vb2d0_rows": [x["label"] for x in res["rows"] if x["arm"] == "VB2D0"],
         "weight_decay_by_arm": sorted({(x["arm"], str(x["context"].get("weight_decay"))) for x in res["rows"]})}
    with open(os.path.join(a.out, "REPRODUCTION_GATE.json"), "x") as f:
        json.dump(g, f, indent=1)
    print(json.dumps({k: g[k] for k in ("vb2_rows", "pass", "exact", "complete", "weight_decay_by_arm")}))
    return 0 if g["pass"] and g["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
