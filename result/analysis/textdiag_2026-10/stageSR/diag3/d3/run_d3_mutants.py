"""Mutation battery for d3_shift.py. Each mutant disables one whole condition (or flips one formula) in a COPY of the d3
folder under a scratch directory; the real folder is never modified. The unmutated copy must pass first. A mutant is detected
when the copied test suite fails (rc != 0) with at least one FAILED test (not a collection error).

Usage: run_d3_mutants.py --scratch DIR --out mutants.json [--only M01,M02]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TOOL = "d3_shift.py"
MUTANTS = [
    ("M01", "shape check", "    if tuple(t.shape) != tuple(t0.shape):\n", "    if False:\n"),
    ("M02", "dtype check", "    if (t.dtype, t0.dtype) not in ALLOWED_DTYPES:\n", "    if False:\n"),
    ("M03", "finite check", "    if not bool(torch.isfinite(t).all()) or not bool(torch.isfinite(t0).all()):\n", "    if False:\n"),
    ("M04", "mapping missing/extra", "    if missing or extra:\n", "    if False:\n"),
    ("M05", "stray part keys", "            if stray:\n", "            if False:\n"),
    ("M06", "FZ control condition", "    if bad:\n        raise D3Error(f\"{row_label}", "    if False:\n        raise D3Error(f\"{row_label}"),
    ("M07", "FZ control not invoked", "        if r[\"arm\"] == \"FZ\":\n", "        if False:\n"),
    ("M08", "block-swap condition", "    if not (agg[\"rel\"] is not None and agg[\"rel\"] > 0):\n", "    if False:\n"),
    ("M09", "identity mismatch", "            elif ident[\"identity_sha256\"] != self.identity[\"identity_sha256\"]:\n", "            elif False:\n"),
    ("M10", "runtime record == manifest", "    if rt.get(\"checkpoint_sha256\") != r[\"ckpt_sha256_record\"]:\n", "    if False:\n"),
    ("M11", "runtime epoch", "    if int(rt.get(\"checkpoint_epoch_zero_based\", -1)) != int(r[\"epoch\"]):\n", "    if False:\n"),
    ("M12", "runtime path", "    if os.path.realpath(rt.get(\"checkpoint_path\", \"\")) != os.path.realpath(r[\"ckpt_path\"]):\n", "    if False:\n"),
    ("M13", "arm args", "    bad = {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]}\n", "    bad = {}\n"),
    ("M14", "args cache dir", "    if os.path.realpath(args.get(\"siglip2_feature_cache_dir\", \"\")) != os.path.realpath(r[\"cache_dir\"]):\n", "    if False:\n"),
    ("M15", "read_checked sha", "    if got != expected:\n", "    if False:\n"),
    ("M16", "forbidden path", "        if frag in str(path) or frag in p:\n", "        if False:\n"),
    ("M17", "first row FZ", "    if m[\"rows\"][0][\"arm\"] != \"FZ\":\n", "    if False:\n"),
    ("M18", "duplicate rows", "    if len(set(keys)) != len(keys):\n", "    if False:\n"),
    ("M19", "output exists", "    if os.path.exists(out_dir):\n", "    if False:\n"),
    ("M20", "arithmetic control gate", "    if not all(checks.values()):\n", "    if False:\n"),
    ("M21", "radial sign", "        radial = dot / ref_sq\n", "        radial = -dot / ref_sq\n"),
    ("M22", "rel denominator", "        rel, orth_rel = math.sqrt(d_sq) / n0, math.sqrt(orth_sq) / n0\n",
     "        rel, orth_rel = math.sqrt(d_sq), math.sqrt(orth_sq) / n0\n"),
    ("M23", "zero-norm NA", "    if n0 > 0:\n", "    if True:\n"),
    ("M24", "manifest required fields", "        if miss:\n", "        if False:\n"),
    ("M25", "manifest role", "        if r[\"role\"] not in (\"endpoint\", \"trajectory\"):\n", "        if False:\n"),
    ("M26", "state-dict type", "    if not isinstance(sd, dict):\n", "    if False:\n"),
    ("M27", "block swap not run", "        if part == \"vision\" and not swap_done.get(\"vision\"):\n", "        if False:\n"),
    ("M28", "aggregate pooling", "    out = {\"n_tensors\": len(stats), \"numel\": sum(s[\"numel\"] for s in stats), \"ref_norm\": math.sqrt(ref_sq),\n",
     "    ref_sq = stats[0][\"_ref_sq\"] if stats else 0.0\n    out = {\"n_tensors\": len(stats), \"numel\": sum(s[\"numel\"] for s in stats), \"ref_norm\": math.sqrt(ref_sq),\n"),
    ("M29", "unpickling refusal", "    except Exception as e:  # noqa: BLE001 -- any unpickling failure is a refusal, not a retry\n        raise D3Error(",
     "    except ZeroDivisionError as e:  # mutant\n        raise D3Error("),
]


def run_copy(scratch, name, src_text, mutated):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__", "out*", "mutants*.json"))
    with open(os.path.join(d, TOOL), "w") as f:
        f.write(mutated if mutated is not None else src_text)
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d,
                       capture_output=True, text=True, timeout=600, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = sorted(set(re.findall(r"^FAILED (\S+)", p.stdout, re.M)))
    errors = "error" in p.stdout.splitlines()[-1] if p.stdout.strip() else True
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "", errors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    os.makedirs(a.scratch, exist_ok=True)
    src = open(os.path.join(HERE, TOOL)).read()
    rc, failed, last, _ = run_copy(a.scratch, "baseline", src, None)
    res = {"tool_sha_note": "see PINS", "baseline": {"rc": rc, "last": last}, "mutants": []}
    if rc != 0:
        res["error"] = "unmutated copy failed; battery not run"
        json.dump(res, open(a.out, "w"), indent=1)
        print("[d3-mut] baseline failed:", last)
        return 2
    only = set(x for x in a.only.split(",") if x)
    for mid, what, old, new in MUTANTS:
        if only and mid not in only:
            continue
        n = src.count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[d3-mut] {mid} pattern count {n}")
            continue
        rc, failed, last, err = run_copy(a.scratch, mid, src, src.replace(old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[d3-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    n_app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(n_app), "detected": sum(m["detected"] for m in n_app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[d3-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
