"""VB2D0 D3 (2026-11-27; contract VB2D0_SCORING_PRENOTE_20261127.md 144c1653 §3.4): the relative parameter shift of the vision suffix
copies (blocks 10-11) against the verified pretrained snapshot, for VB2D0 next to VB2, with the ACCEPTED tool and definitions unchanged.
A thin wrapper: stageSR/diag3/d3/d3_shift.py (886af97b, the tool of the accepted 11-26 D3 run) is loaded from its pinned path, its sha is
checked, and ONE arm is registered: ARM_EXPECT["VB2D0"] = ARM_EXPECT["VB2"] (vision suffix on, blocks 10,11 trained, text suffix off),
ARM_PARTS["VB2D0"] = ("vision",). Everything else (rel / radial / orth_rel, aggregates, all-tensor and matrices-only, the FZ negative
control first, the block-swap control, byte checks of every checkpoint against its run's own runtime record) is d3_shift.run itself.
Reproduction gate (after the run): every VB2 row of this run must equal the stored accepted D3 row with the same label
(stageSR/diag3/d3/out_d3_s42/D3_shift.json): the same checkpoint sha and the same per-tensor values and aggregates (floats within a
relative 1e-12; the exactness is reported). The weight decay of each row is in its "context" (args), so 0.0 vs 0.06 is recorded.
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
    """VB2 rows of this run vs the stored accepted D3 rows. Returns (problems, n_rows, exact)."""
    S = {r["label"]: r for r in stored["rows"] if r["arm"] == "VB2"}
    N = {r["label"]: r for r in res["rows"] if r["arm"] == "VB2"}
    probs = []
    if not N or set(N) != set(S):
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
    g = {"vb2_rows": n, "pass": not probs, "exact": exact, "rel_tol": REL_TOL, "problems": probs[:20], "stored": STORED,
         "stored_sha256": a.stored_sha256, "tool": D3_TOOL, "tool_sha256": sha(D3_TOOL),
         "vb2d0_rows": [x["label"] for x in res["rows"] if x["arm"] == "VB2D0"],
         "weight_decay_by_arm": sorted({(x["arm"], str(x["context"].get("weight_decay"))) for x in res["rows"]})}
    with open(os.path.join(a.out, "REPRODUCTION_GATE.json"), "x") as f:
        json.dump(g, f, indent=1)
    print(json.dumps({k: g[k] for k in ("vb2_rows", "pass", "exact", "weight_decay_by_arm")}))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
