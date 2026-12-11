"""Mutation battery for b0_target.py. Each mutant disables one whole condition (or flips one formula) in a COPY of the b0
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
TOOL = "b0_target.py"
MUTANTS = [
    ("B01", "confidence threshold zeroing", "    conf = torch.where(conf_raw > conf_threshold, conf_raw, torch.zeros_like(conf_raw)) if conf_threshold > 0 else conf_raw\n", "    conf = conf_raw\n"),
    ("B02", "inactive-codeword mask", "        if active_mask is not None:\n", "        if False:\n"),
    ("B03", "tau_t division", "        logits_t = z_t_n[:, m, :] @ cb_n[m].T / max(float(tau_t), 1e-6)\n", "        logits_t = z_t_n[:, m, :] @ cb_n[m].T\n"),
    ("B04", "local slot range", "    for m in range(1, M):\n        logits_t", "    for m in range(0, M - 1):\n        logits_t"),
    ("B05", "codon id formula", "    return (16 * nt[..., 0] + 4 * nt[..., 1] + nt[..., 2]).long()\n", "    return (nt[..., 0] + 4 * nt[..., 1] + 16 * nt[..., 2]).long()\n"),
    ("B06", "kept-pair restriction", "    return judged & keep_q[:, None] & keep_g[None, :]\n", "    return judged\n"),
    ("B07", "enabled-args value", "        elif got != v:\n", "        elif False:\n"),
    ("B08", "flag must be absent", "            if k in raw:\n", "            if False:\n"),
    ("B09", "model path verdict", "    if bad:\n        raise B0Error(f\"model text path", "    if False:\n        raise B0Error(f\"model text path"),
    ("B10", "dropout / batch-norm check", "            (isinstance(mod, nn.Dropout) and mod.p > 0) or isinstance(mod, nn.modules.batchnorm._BatchNorm)\n", "            False\n"),
    ("B11", "checkpoint identity", "    if got != CKPT_SHA or runtime.get(\"checkpoint_sha256\") != CKPT_SHA or int(runtime.get(\"checkpoint_epoch_zero_based\", -1)) != 44:\n", "    if False:\n"),
    ("B12", "row alignment", "    if list(a) != list(b):\n", "    if False:\n"),
    ("B13", "equivalence verdict", "    if not (max_abs <= TOL_EQ and same_targets):\n", "    if False:\n"),
    ("B14", "determinism verdict", "    if set(first) != set(again) or not all(torch.equal(first[k], again[k]) for k in first):\n", "    if False:\n"),
    ("B15", "state invariance verdict", "    if h0 != h1:\n", "    if False:\n"),
    ("B16", "state hash covers bytes", "        h.update(t.numpy().tobytes())\n", "        pass\n"),
    ("B17", "finite check", "        if not bool(torch.isfinite(t).all()):\n", "        if False:\n"),
    ("B18", "confidence normalisation", "        conf_raw = (1.0 - ent / log_K).clamp(0.0, 1.0)\n", "        conf_raw = (1.0 - ent).clamp(0.0, 1.0)\n"),
    ("B19", "text-DNA call flags", "allow_mm_ema=False, deterministic_codon=True, local_global_context=None)\n", "allow_mm_ema=True, deterministic_codon=True, local_global_context=None)\n"),
    ("B20", "output exists", "    if os.path.exists(out_path):\n", "    if False:\n"),
    ("B21", "CLI refusal rc", "        return 1\n    print(f\"[b0] done", "        return 0\n    print(f\"[b0] done"),
    ("B22", "codebook / token shape check", "    if codebooks.shape[0] != M or codebooks.shape[2] != D:\n", "    if False:\n"),
    ("B23", "v2A modules imported before env fix", "    if loaded:\n        raise B0Error(f\"{PARTS_ENV}", "    if False:\n        raise B0Error(f\"{PARTS_ENV}"),
    ("B24", "v2A env forced", "    environ[PARTS_ENV] = str(N_PARTS_FIXED)\n", "    pass\n"),
    ("B25", "v2A effective part counts", "    bad = {k: v for k, v in got.items() if v != N_PARTS_FIXED}\n", "    bad = {}\n"),
    ("B26", "v2B effective args", "        if k not in eff or norm_value(eff[k]) != norm_value(v):\n", "        if False:\n"),
    ("B27", "v2B config missing", "    if not os.path.isfile(config_path):\n", "    if False:\n"),
    ("B28", "v2B helper selects config", "    if sel is None or os.path.realpath(sel) != os.path.realpath(config_path):\n", "    if False:\n"),
    ("B29", "v2B helper cannot read", "    if neg_helper is None:\n", "    if False:\n"),
    ("B30", "v2B negatives agree", "    if neg_helper != neg_mine:\n", "    if False:\n"),
    ("B31", "v2B config unchanged during parse", "    if sha_file(config_path) != h0:\n", "    if False:\n"),
    ("B32", "v2B effective vs config", "    if mism:\n", "    if False:\n"),
    ("B33", "v2C model grounded_text_routing", "        \"grounded_text_routing off\": not bool(getattr(model, \"grounded_text_routing\", False)),\n", "        \"grounded_text_routing off\": True,\n"),
    ("B34", "v2B decode refusal", "    except Exception as e:  # noqa: BLE001 -- an unreadable config.pt is a refusal\n", "    except ZeroDivisionError as e:  # mutant\n"),
    ("B35", "v2 matched kept mask", "                kept[name] = pair_block(equal, share, jk)\n", "                kept[name] = pair_block(equal, share, judged)\n"),
    ("B36", "v2B sign repairs recorded", "    repairs = {k: [repr(raw_ns[k]), repr(eff[k])] for k in eff if k in raw_ns and raw_ns[k] != eff[k]}\n", "    repairs = {}\n"),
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
        print("[b0-mut] baseline failed:", last)
        return 2
    only = set(x for x in a.only.split(",") if x)
    for mid, what, old, new in MUTANTS:
        if only and mid not in only:
            continue
        n = src.count(old)
        if n != 1:
            res["mutants"].append({"id": mid, "what": what, "status": f"NOT APPLIED (pattern count {n})"})
            print(f"[b0-mut] {mid} pattern count {n}")
            continue
        rc, failed, last, err = run_copy(a.scratch, mid, src, src.replace(old, new))
        det = rc != 0 and bool(failed)
        res["mutants"].append({"id": mid, "what": what, "detected": det, "rc": rc, "failed_tests": failed, "last": last})
        print(f"[b0-mut] {mid} {what}: {'DETECTED' if det else 'MISSED'} ({last})", flush=True)
    n_app = [m for m in res["mutants"] if "detected" in m]
    res["summary"] = {"applied": len(n_app), "detected": sum(m["detected"] for m in n_app),
                      "not_applied": [m["id"] for m in res["mutants"] if "detected" not in m]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("[b0-mut] summary", res["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
