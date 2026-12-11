"""Mutation battery for tcsr_check.py / tcsr_table.py. Each mutant disables one whole condition (or flips one formula) in a
COPY of the tcsr folder under a scratch directory; the real folder is never modified. The unmutated copy must pass first.
Detected = the copied suite fails with at least one FAILED test. Usage: run_tcsr_mutants.py --scratch DIR --out mutants.json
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
CK, TB = "tcsr_check.py", "tcsr_table.py"
MUTANTS = [
    ("T01", CK, "checkpoint bytes", '    if sha(e["checkpoint"]) != e["checkpoint_sha256"]:\n', "    if False:\n"),
    ("T02", CK, "runtime changed", '    if sha(e["runtime"]) != e["runtime_sha256"]:\n', "    if False:\n"),
    ("T03", CK, "runtime record", '    if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:\n', "    if False:\n"),
    ("T04", CK, "runtime epoch", '    if int(rt.get("checkpoint_epoch_zero_based", -1)) != EPOCH:\n', "    if False:\n"),
    ("T05", CK, "args/config changed", '        if sha(e[k]) != e[f"{k}_sha256"]:\n', "        if False:\n"),
    ("T06", CK, "CTRL reference changed", '        if sha(ref["code"]) != ref["code_sha256"] or sha(ref["sidecar"]) != ref["sidecar_sha256"]:\n', "        if False:\n"),
    ("T07", CK, "BASE record changed", '        if sha(ref["record"]) != ref["record_sha256"]:\n', "        if False:\n"),
    ("T08", CK, "unknown reference kind", '    elif ref.get("kind") != "none":\n', "    elif False:\n"),
    ("T09", CK, "output exists", '    if os.path.exists(e["out_npz"]):\n', "    if False:\n"),
    ("T10", CK, "manifest sha", "    if sha(path) != expected_sha:\n", "    if False:\n"),
    ("T11", CK, "wrapper BIOG", '        "wrapper_mode_BIOG": (side.get("wrapper") or {}).get("mode") == "BIOG",\n', '        "wrapper_mode_BIOG": True,\n'),
    ("T12", CK, "device cpu", '        "device_cpu": side.get("device") == "cpu",\n', '        "device_cpu": True,\n'),
    ("T13", CK, "same run dir", '        "same_run_epoch_dir": run_rel(side.get("result_dir", "")) is not None and run_rel(side.get("result_dir", "")) == run_rel(e["epoch_dir"]),\n', '        "same_run_epoch_dir": True,\n'),
    ("T14", CK, "checkpoint sha equal", '        "checkpoint_sha_equal": side.get("checkpoint_sha256") == e["checkpoint_sha256"],\n', '        "checkpoint_sha_equal": True,\n'),
    ("T15", CK, "epoch 44", '        "epoch_44": side.get("epoch") == EPOCH,\n', '        "epoch_44": True,\n'),
    ("T16", CK, "n_query", '        "n_query_1000": side.get("n_query") == N_Q,\n', '        "n_query_1000": True,\n'),
    ("T17", CK, "n_gallery", '        "n_gallery_9000": side.get("n_gallery") == N_G,\n', '        "n_gallery_9000": True,\n'),
    ("T18", CK, "legacy vs compat", '        "legacy_vs_compat": v_leg is not None and v_cmp is not None and abs(v_leg - v_cmp) <= TOL,\n', '        "legacy_vs_compat": True,\n'),
    ("T19", CK, "imports pinned", '    gate["imported_sources_pinned"] = not unpinned\n', '    gate["imported_sources_pinned"] = True\n'),
    ("T20", CK, "imports recorded", '    gate["imported_sources_recorded"] = bool(imp)\n', '    gate["imported_sources_recorded"] = True\n'),
    ("T21", CK, "CTRL arrays", '        gate["ctrl_arrays_equal_attempt2"] = ok\n', '        gate["ctrl_arrays_equal_attempt2"] = True\n'),
    ("T22", CK, "CTRL legacy", '        gate["ctrl_legacy_equal_attempt2"] = v_leg is not None and abs(v_leg - ref["legacy_mAP_at_R"]) <= TOL\n', '        gate["ctrl_legacy_equal_attempt2"] = True\n'),
    ("T23", CK, "array keys", "    if set(a) != set(b):\n", "    if False:\n"),
    ("T24", CK, "array dtype/shape/value", "        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]):\n", "        if False:\n"),
    ("T25", CK, "CLI refusal rc", "        return 1\n\n\nif __name__", "        return 0\n\n\nif __name__"),
    ("T26", TB, "CI class from ends", '    return ("▲" if vals["lo"] > 0 else ("▼" if vals["hi"] < 0 else "○")), None\n', '    return ("▲" if vals["diff"] > 0 else ("▼" if vals["diff"] < 0 else "○")), None\n'),
    ("T27", TB, "n=0 with non-null interval", "        if any(v is not None for v in vals.values()):\n", "        if False:\n"),
    ("T28", TB, "finite interval", "    if not all(_finite_number(v) for v in vals.values()):\n", "    if False:\n"),
    ("T29", TB, "reversed interval", '    if vals["lo"] > vals["hi"]:\n', "    if False:\n"),
    ("T30", TB, "integer count", "    if not _finite_number(x) or x < 0 or float(x) != float(round(x)):\n", "    if False:\n"),
    ("T31", TB, "supports within J", "    if S > J or E > J:\n", "    if False:\n"),
    ("T32", TB, "TP integer tolerance", "    if abs(v - t) > TOL_COUNT:\n", "    if False:\n"),
    ("T33", TB, "TP agreement", "    if tp_r != tp_p:\n", "    if False:\n"),
    ("T34", TB, "FP bound", "    if FP > J - S:\n", "    if False:\n"),
    ("T35", TB, "U1 denominator", "    u1 = None if J - S == 0 else FP / (J - S)\n", "    u1 = None if J - S == 0 else FP / J\n"),
    ("T36", TB, "NA label", '    if any(m == "NA" for m in marks):\n', "    if False:\n"),
    ("T37", TB, "population check", '        if not (r.get("population_check") or {}).get("same_rows_same_order"):\n', "        if False:\n"),
    ("T38", TB, "consistent label", '    if all(m == "▲" for m in marks):\n', '    if any(m == "▲" for m in marks):\n'),
    ("T39", TB, "table exists refusal", "    if os.path.exists(a.out):\n", "    if False:\n"),
    ("T40", TB, "rate range", "    if not _finite_number(rate) or rate < 0 or rate > 1:\n", "    if False:\n"),
    ("T41", TB, "rate missing with positive support", "    if tp_r is None or tp_p is None:\n", "    if False:\n"),
    ("T42", TB, "TP range (expected equivalent: implied by the rate-range checks)", "    if not 0 <= TP <= min(S, E):\n", "    if False:\n"),
    ("T43", TB, "TP from counts (S = 0 / E = 0 -> 0)", "    tp_p = 0 if E == 0 else _tp_from(p.get(\"precision\"), E, \"precision\")\n", "    tp_p = _tp_from(p.get(\"precision\"), E, \"precision\")\n"),
]


def run_copy(scratch, name, mutate):
    d = os.path.join(scratch, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE, d, ignore=shutil.ignore_patterns("__pycache__", "out", "mutants*.json"))
    if mutate:
        f, old, new = mutate
        p = os.path.join(d, f)
        s = open(p).read()
        open(p, "w").write(s.replace(old, new))
    bt = os.path.join(scratch, name + "_bt")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={bt}", "tests/"], cwd=d,
                       capture_output=True, text=True, timeout=600, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    failed = sorted(set(re.findall(r"^FAILED (\S+)", p.stdout, re.M)))
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(bt, ignore_errors=True)
    return p.returncode, failed, last


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.scratch, exist_ok=True)
    rc, _, last = run_copy(a.scratch, "baseline", None)
    res = {"baseline": {"rc": rc, "last": last}, "mutants": []}
    if rc != 0:
        json.dump(res, open(a.out, "w"), indent=1)
        print("[tcsr-mut] baseline failed:", last)
        return 2
    for mid, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[tcsr-mut] {mid} pattern count {n}")
            continue
        rc, failed, last = run_copy(a.scratch, mid, (f, old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "file": f, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[tcsr-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[tcsr-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
