"""Mutation battery for wx_diag.py (copy of stageSR/tcrt/run_tcrt_mutants.py): each mutant disables one whole condition in a COPY of the tcrt folder under a scratch
directory (the real folder is never modified). The unmutated copy must pass first. Detected = the copied suite fails with >= 1 FAILED test.
Usage: run_tcrt_mutants.py --scratch DIR --out mutants.json"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
WX = "wx_diag.py"
MUTANTS = [
    ("X01", WX, "static checkpoint / file bytes (v3 line)", '            if not e.get(k) or not os.path.isfile(e[k]) or sha256(e[k]) != e.get(f"{k}_sha256"):\n', '            if False:\n'),
    ("X02", WX, "static runtime sidecar sha", '        if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:\n', '        if False:\n'),
    ("X03", WX, "static epoch", '        if int(rt.get("checkpoint_epoch_zero_based", -1)) != int(e["epoch"]):\n', '        if False:\n'),
    ("X04", WX, "static output exists", '        if os.path.exists(e["out"]):\n', '        if False:\n'),
    ("X05", WX, "gate cos p01", '= (r["rows"]["cos_live_cache_p01"] or 0) >= CTRL_GATE["cos_live_cache_p01_min"]\n', '= True\n'),
    ("X06", WX, "gate live-cache shift", '= v is not None and v <= CTRL_GATE["raw_live_minus_cache_mean_max"]\n', '= True\n'),
    ("X07", WX, "gate anchors", '= all(x is not None and x >= CTRL_GATE["anchor_cos_median_min"] for x in a)\n', '= True\n'),
    ("X08", WX, "gate part-B calls", '    ok["part B ran: one live whitening call per batch"] = res["part_b"]["live_whitening_calls_per_batch"] == [1] * N_BATCH\n', '    ok["part B ran: one live whitening call per batch"] = True\n'),
    ("X09", WX, "gate zero-norm", '= r["rows"]["zero_norm_live"] == 0 and r["rows"]["zero_norm_cache"] == 0\n', '= True\n'),
    ("X10", WX, "VJP uses W transpose", "    pred = gy @ np.asarray(W, dtype=np.float64).T\n", "    pred = gy\n"),
    ("X11", WX, "gain NA on zero upstream", "    if ny == 0.0:\n", "    if False:\n"),
    ("X12", WX, "low-variance half", "    return np.asarray(U, dtype=np.float64)[:, S < np.median(S)]\n", "    return np.asarray(U, dtype=np.float64)[:, S > np.median(S)]\n"),
    ("X13", WX, "live-minus-cache in raw space", '"live_minus_cache_mean": na(np.linalg.norm(ml - mc), s), "spread": s},', '"live_minus_cache_mean": na(np.linalg.norm(ml - mu), s), "spread": s},'),
    ("X14", WX, "whitening applied", "    return (np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) @ np.asarray(W, dtype=np.float64)\n", "    return (np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64))\n"),
    ("X15", WX, "zero-norm count", '"zero_norm_cache": int(np.sum(nc == 0)),', '"zero_norm_cache": 0,'),
    ("X16", WX, "capture keyed on the live leaf (expected equivalent: no other whitening input requires grad in this call graph)", '        if _st["leaf"] is not None and x is _st["leaf"]:\n', '        if x.requires_grad:\n'),
    ("X17", WX, "live output becomes a leaf", '            leaf = out.detach().requires_grad_(True)\n', '            leaf = out\n'),
    ("X18", WX, "check one live call", '    if st["live_calls"] != 1:\n', '    if False:\n'),
    ("X19", WX, "check one capture", '    if len(st["cap"]) != 1:\n', '    if False:\n'),
    ("X20", WX, "check offset / columns", '    if off != 0 or x.shape[1] != n_cols or y.shape != x.shape:\n', '    if False:\n'),
    ("X21", WX, "rows same population", '"same_population": bool(len(got) == len(exp) == n_expected and np.array_equal(got, exp))}', '"same_population": True}'),
    ("X22", WX, "static read set", '            if not os.path.isfile(path) or sha256(path) != h:\n', '            if False:\n'),
    ("X23", WX, "static no read set", '        if not rs:\n            p.append("no read set")\n', '        if False:\n            p.append("no read set")\n'),
    ("X24", WX, "state digest parameters (v3 form)", '    h = {f"param:{k}": _tensor_digest(v) for k, v in m.named_parameters()}\n', '    h = {}\n'),
    # ---- v3 (supervision fa18c088 W2a / W2b / W3 and the main gates) ----
    ("Y01", WX, "config bytes = manifest", '    if not os.path.isfile(entry["config"]) or sha256(entry["config"]) != entry["config_sha256"]:\n', '    if False:\n'),
    ("Y02", WX, "config is a non-empty str-key dict", '    if not isinstance(cfg, dict) or not cfg or not all(isinstance(k, str) for k in cfg):\n', '    if False:\n'),
    ("Y03", WX, "args keys present in config", '    if missing:\n', '    if False:\n'),
    ("Y04", WX, "only the training-end extra keys", '    if set(extra) - CFG_EXTRA_OK:\n', '    if False:\n'),
    ("Y05", WX, "args.txt = printed config", '    if bad_raw:\n', '    if False:\n'),
    ("Y06", WX, "loader keys = args keys", '    if set(vals) != set(raw):\n', '    if False:\n'),
    ("Y07", WX, "loader values = config", '    if bad:\n        probs.append(f"loader (sign-restored)', '    if False:\n        probs.append(f"loader (sign-restored)'),
    ("Y08", WX, "bool / None by identity", '        return lv is cv\n', '        return True\n'),
    ("Y09", WX, "numbers by value incl. sign", '        return isinstance(lv, (int, float)) and not isinstance(lv, bool) and math.isfinite(float(cv)) and float(lv) == float(cv)\n', '        return True\n'),
    ("Y10", WX, "the rest by str", '    return str(lv) == str(cv)\n', '    return True\n'),
    ("Y11", WX, "loader override value", '(vals.get(k) == LOADER_OVERRIDES[k] if k in LOADER_OVERRIDES', '(True if k in LOADER_OVERRIDES'),
    ("Y12", WX, "a loader failure refuses", '            p = [f"loader failed: {type(ex).__name__}: {ex}"]\n', '            p = []\n'),
    ("Y13", WX, "static checks the train list bytes", '"opt_rows",\n                  "train_list"):\n', '"opt_rows"):\n'),
    ("Y14", WX, "train list in the read set", '        if e.get("train_list") and e["train_list"] not in rs:', '        if False:'),
    ("Y15", WX, "loader reads the manifest train list", '    if tl != entry.get("train_list") or not os.path.isfile(tl) or sha256(tl) != entry.get("train_list_sha256"):\n', '    if False:\n'),
    ("Y16", WX, "selected rows digest keeps the order", '    r = np.asarray(rows, dtype=np.int64)\n', '    r = np.sort(np.asarray(rows, dtype=np.int64))\n'),
    ("Y17", WX, "digest covers non-persistent buffers", '    h.update({f"buffer:{k}": _tensor_digest(v) for k, v in m.named_buffers()})\n', '    h.update({f"buffer:{k}": _tensor_digest(v) for k, v in m.named_buffers() if k in m.state_dict()})\n'),
    ("Y18", WX, "digest includes dtype / shape", '    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())\n', '    h = hashlib.sha256()\n'),
    ("Y19", WX, "main static refuses a config failure", '        return 1 if any(bad.values()) or any(cfg.values()) else 0\n', '        return 1 if any(bad.values()) else 0\n'),
    ("Y20", WX, "main real runs the config preflight", '    bad = static_check({"entries": e})[a.entry] + config_preflight({"entries": e})[a.entry]\n', '    bad = static_check({"entries": e})[a.entry]\n'),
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
        print("[wx-mut] baseline failed:", last)
        return 2
    for mid, f, what, old, new in MUTANTS:
        n = open(os.path.join(HERE, f)).read().count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[wx-mut] {mid} pattern count {n}")
            continue
        rc, failed, last = run_copy(a.scratch, mid, (f, old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "file": f, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[wx-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(app), "detected": sum(m["detected"] for m in app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[wx-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
