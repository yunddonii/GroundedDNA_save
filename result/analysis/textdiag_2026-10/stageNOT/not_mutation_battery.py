"""(2026-12-03, NOT package) Mutation battery: one weakened COPY per gate condition, made under a scratch directory (never in the shared
tree); the focused test file is run against each copy and must FAIL (pytest rc 1 with 'N failed' and no collection 'error'); the
unmutated copy must pass first (rc 0). Each mutation replaces exactly one occurrence of its text (else the battery stops) and disables
the WHOLE condition.

  python -B -I not_mutation_battery.py SUITE SCRATCH_DIR OUT_JSON   SUITE = bind | official_verify | score | features | encode | runner
Copies: stageNOT/*.py, stageNOT/*.sh, stageNOT/tests/*.py, stageNOT/official/*.py, stageNOT/official/tests/*.py, stageNOT/official/*.txt
(named files only, never a directory tree with outputs). pytest: -p no:cacheprovider, a neutral ini, basetemp under SCRATCH_DIR.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

NOT = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"

SUITES = {
    "bind": {
        "test": "tests/test_not_bind_endpoint.py",
        "mutants": [
            ("B1 identity", "not_bind_endpoint.py",
             'if (rec.get("method"), rec.get("dataset"), int(rec.get("seed", -1))) != (a.method, a.dataset, a.seed):',
             "if False:"),
            ("B1 sealed kind", "not_bind_endpoint.py",
             '''        if rec.get("selection_kind") not in ("estar_sealed_verify_selection", "estar_sealed_verify_selection_reused") \\
                or rec.get("is_estar") is not True or rec.get("smoke_horizon") is not None:''',
             "        if False:"),
            ("B1 smoke kind", "not_bind_endpoint.py",
             '''    elif not (rec.get("selection_kind") == "smoke_short_grid_not_estar" and rec.get("is_estar") is False
              and rec.get("smoke_horizon") == smoke):''',
             "    elif False:"),
            ("B2 driver config check", "not_bind_endpoint.py", "drv._verify_common_config(cfg,", "(lambda *x, **k: None)(cfg,"),
            ("B2 stop flag", "not_bind_endpoint.py", 'if cfg.get("stop_before_test") is not True:', "if False:"),
            ("B3 checkpoint set", "not_bind_endpoint.py", 'if ckpts != [f"epoch_{E:03d}.pth"]:',
             'if not (f"epoch_{E:03d}.pth" in ckpts or True):'),
            ("B3 forbidden files", "not_bind_endpoint.py", "    if forbidden:\n", "    if False:\n"),
            ("B3 log rows", "not_bind_endpoint.py", 'if [int(r["epoch"]) for r in rows] != list(range(E + 1)):', "if False:"),
            ("B4 epoch", "not_bind_endpoint.py", 'if int(payload.get("epoch", -1)) != E:', "if False:"),
            ("B4 config", "not_bind_endpoint.py", "    if diff:\n", "    if False:\n"),
            ("B4 strict load", "not_bind_endpoint.py", 'model.load_state_dict(payload["model"], strict=True)',
             'model.load_state_dict(payload["model"], strict=False)'),
            ("B5 script / exit", "not_bind_endpoint.py",
             'if trace.get("script") != os.path.realpath(TRAINER) or trace.get("exit") not in (0, "0"):', "if False:"),
            ("B5 opens", "not_bind_endpoint.py", 'if trace.get("official_opens") != [] or trace.get("data_opens") != []:', "if False:"),
            ("B5 argv", "not_bind_endpoint.py", 'if [str(x) for x in trace.get("argv", [])] != want[1:]:', "if False:"),
            ("main existing out", "not_bind_endpoint.py", "    if os.path.exists(a.out):\n        print(", "    if False:\n        print("),
        ],
    },
}

_V = "official/not_official_verify.py"
SUITES["official_verify"] = {
    "test": "official/tests/test_not_official_verify.py",
    "mutants": [(n, _V, o, r) for n, o, r in [
        ("duplicate endpoint", "if key in seen:", "if False:"),
        ("unexpected endpoint", "if key[0] not in METHODS or key[1] not in DATASETS or key[2] not in SEEDS:", "if False:"),
        ("file / run_tag", 'if os.path.basename(p) != tag(*key) + ".json" or r.get("run_tag") != tag(*key):', "if False:"),
        ("smoke endpoint", 'if r.get("is_smoke") is not False or r.get("smoke_horizon") is not None:', "if False:"),
        ("unbound checkpoint sha", 'if not os.path.isfile(ck) or sha(ck) != r["checkpoint"]["sha256"]:', "if False:"),
        ("epoch not last", 'if int(r["epoch"]) != int(r["effective_args"]["epochs"]) - 1:', "if False:"),
        ("missing endpoints", '    if missing:\n        raise GateError(f"missing endpoints', '    if False:\n        raise GateError(f"missing endpoints'),
        ("training run status", 'if "run done rc=0" not in st or "exec_manifest_end=OK" not in st:', "if False:"),
        ("cells.jsonl", 'if len(rows) != 18 or len(set(cells)) != 18 or any(r["rc"] != 0 for r in rows):', "if False:"),
        ("stored record entry", 'if len(hits) != 1 or hits[0].get("status") != "ok":', "if False:"),
        ("build: manifest exists", '    if os.path.exists(out):\n        raise GateError(f"{out} exists")',
         '    if False:\n        raise GateError(f"{out} exists")'),
        ("build: output root exists", "    if os.path.exists(out_root):\n", "    if False:\n"),
        ("entry: manifest sha", "if sha(man_path) != want:", "if False:"),
        ("entry: bound files", '    if bad:\n        raise GateError(f"bound files changed', '    if False:\n        raise GateError(f"bound files changed'),
        ("preflight: output root", '    if os.path.exists(man["out_root"]):\n', "    if False:\n"),
        ("preflight: 18 cells", "if sorted(keys) != sorted((m, d, s) for m in METHODS for d in DATASETS for s in SEEDS) or len(set(keys)) != 18:",
         "if False:"),
        ("preflight: endpoint bound", 'if man["files"].get(e["checkpoint"]) != e["checkpoint_sha256"] or man["files"].get(e["record"]) != e["record_sha256"]:',
         "if False:"),
        ("preflight: record checkpoint sha", 'if json.load(open(e["record"]))["checkpoint"]["sha256"] != e["checkpoint_sha256"]:', "if False:"),
        ("features: positive control", 'if not (pc.get("pass") is True and pc.get("dataset") == d and sha(meta["pc"]["path"]) == meta["pc"]["sha256"]):',
         "if False:"),
        ("features: pc record bytes (conjunct)", ' and sha(meta["pc"]["path"]) == meta["pc"]["sha256"]):', "):"),
        ("features: N", 'if (meta["n_query"], meta["n_database"]) != (ref["n_query"], ref["n_db"]):', "if False:"),
        ("features: ids / rows / dtype", 'if not (len(ids) == len(set(ids)) == meta["N"] == vg.shape[0] and vg.shape[1] == 512 and vg.dtype == np.float16):',
         "if False:"),
        ("features: finite", "if not np.isfinite(np.asarray(vg, dtype=np.float32)).all():", "if False:"),
        ("encode/gf: loaded checkpoint", 'if r is None or r["checkpoint_sha256_loaded"] != e["checkpoint_sha256"]:', "if False:"),
        ("encode/gf: code files", 'if any(sha(os.path.join(cd, n)) != h for n, h in r["files"].items()):', "if False:"),
        ("encode/gf: N", 'if (r["n_query"], r["n_db"]) != (man["references"][d]["n_query"], man["references"][d]["n_db"]):', "if False:"),
        ("gf: binds raw.npz", 'if side["source_sha256"] != sha(os.path.join(cd, "raw.npz")) or not os.path.isfile(os.path.join(cd, "raw_gf.npz")):',
         "if False:"),
        ("encode/gf: extra endpoints", 'if len(got) != len(man["endpoints"][d]):', "if False:"),
        ("score: rows / replay / tags", 'if not (s["all_ok"] and s["replay"]["ok"] and tags == sorted(e["run_tag"] for e in man["endpoints"][d])):',
         "if False:"),
        ("score: all_ok (conjunct)", 'if not (s["all_ok"] and s["replay"]["ok"]', 'if not (s["replay"]["ok"]'),
        ("score: replay ok (conjunct)", 's["all_ok"] and s["replay"]["ok"] and tags', 's["all_ok"] and tags'),
        ("score: tags (conjunct)", ' and tags == sorted(e["run_tag"] for e in man["endpoints"][d])):', "):"),
        ("unknown phase", '        raise GateError(f"unknown phase {name}")', "        pass"),
        ("main: refusal exit 3", "        return 3\n    return 0", "        return 0\n    return 0"),
    ]],
}

_S = "official/not_score.py"
SUITES["score"] = {
    "test": "official/tests/test_not_score.py",
    "mutants": [(n, _S, o, r) for n, o, r in [
        ("identity: file pins", "bad = [p for p, want in files.items() if want is None or sha(p) != want]", "bad = []"),
        ("identity: function file", "if os.path.realpath(fn.__code__.co_filename) != os.path.realpath(path):", "if False:"),
        ("identity: function source", "elif hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != src_pins.get(name):", "elif False:"),
        ("identity: raise", "    if bad:\n        raise ScorerMismatch(", "    if False:\n        raise ScorerMismatch("),
        ("replay: bytes", 'if sha(os.path.join(ref["dir"], n)) != ref["files"][n]:', "if False:"),
        ("replay: ids unique", 'if ids[s] is None:', "if False:"),
        ("replay: N", 'if (len(ids["query"]), len(ids["db"])) != (ref["n_query"], ref["n_db"]):', "if False:"),
        ("replay: status", '    if o is None:\n        raise ReplayMismatch(f"replay status', '    if False:\n        raise ReplayMismatch(f"replay status'),
        ("replay: all tolerances", 'ok = diffs["mAP_at_R"] <= 1e-6 and diffs["db_U_over_N"] <= 1e-9 and diffs["db_pair_collision"] <= 1e-9 and diffs["db_N"] == 0',
         "ok = True"),
        ("replay: mAP tolerance", 'diffs["mAP_at_R"] <= 1e-6 and ', ""),
        ("replay: U/N tolerance", 'diffs["db_U_over_N"] <= 1e-9 and ', ""),
        ("replay: pair tolerance", 'diffs["db_pair_collision"] <= 1e-9 and ', ""),
        ("replay: db_N", ' and diffs["db_N"] == 0', ""),
        ("replay: raise", "    if not ok:\n        raise ReplayMismatch(", "    if False:\n        raise ReplayMismatch("),
        ("row cross-check", 'cc["ok"] = bool(o is not None and all(v for k, v in cc.items() if k != "ok"))', 'cc["ok"] = True'),
        ("row cross-check values (conjunct)", 'cc["ok"] = bool(o is not None and all(v for k, v in cc.items() if k != "ok"))',
         'cc["ok"] = bool(o is not None)'),
        ("main: output exists", '    if os.path.exists(a.out):\n        raise SystemExit(', '    if False:\n        raise SystemExit('),
        ("main: manifest sha", "if sha(a.manifest) != a.man_sha:", "if False:"),
        ("main: replay exit 4", 'print(f"[not-score] REFUSED replay: {e}", file=sys.stderr); return 4',
         'print(f"[not-score] REFUSED replay: {e}", file=sys.stderr); return 0'),
        ("main: row accumulation", 'ok &= st == "ok" and cc["ok"]', "ok &= True"),
        ("main: exit 5", "return 0 if ok else 5", "return 0"),
    ]],
}

_F = "official/not_features.py"
SUITES["features"] = {
    "test": "official/tests/test_not_features.py",
    "mutants": [(n, _F, o, r) for n, o, r in [
        ("relpath guard", 'if not relpath.startswith("images/") or ".." in relpath.split("/"):', "if False:"),
        ("relpath prefix (conjunct)", 'if not relpath.startswith("images/") or ".." in', 'if ".." in'),
        ("relpath dotdot (conjunct)", ' or ".." in relpath.split("/"):', ":"),
        ("feature shape", "if g.shape != (len(idx), 512):", "if False:"),
        ("pc gate", 'res["pass"] = bool(res["n_rows_over_abs"] == 0 and res["n_rows_under_cos"] == 0 and np.isfinite(g).all())', 'res["pass"] = True'),
        ("pc: output exists", '    if os.path.exists(a.out):\n        raise SystemExit(', '    if False:\n        raise SystemExit('),
        ("pc: missing cache rows", "    if missing:\n        rec.update(pass_=False)", "    if False:\n        rec.update(pass_=False)"),
        ("official: pc record", 'if not (pc.get("mode") == "pc" and pc.get("pass") is True and pc.get("dataset") == a.dataset\n'
                                '            and pc.get("tool_sha256") == sha(os.path.abspath(__file__))):', "if False:"),
        ("official: pc mode (conjunct)", 'pc.get("mode") == "pc" and ', ""),
        ("official: pc pass (conjunct)", 'pc.get("pass") is True and pc.get("dataset") == a.dataset', 'pc.get("dataset") == a.dataset'),
        ("official: pc dataset (conjunct)", ' and pc.get("dataset") == a.dataset\n', "\n"),
        ("official: pc tool sha (conjunct)", '            and pc.get("tool_sha256") == sha(os.path.abspath(__file__))):', "            ):"),
        ("official: output exists", '    if os.path.exists(a.out_dir):\n        raise SystemExit(', '    if False:\n        raise SystemExit('),
        ("official: unique relpaths", "            if r not in seen:", "            if True:"),
    ]],
}

_E = "official/not_encode.py"
SUITES["encode"] = {
    "test": "official/tests/test_not_encode.py",
    "mutants": [(n, _E, o, r) for n, o, r in [
        ("E1 checkpoint bytes", 'if hashlib.sha256(blob).hexdigest() != ep["checkpoint_sha256"]:', "if False:"),
        ("E1 endpoint record", 'if sha(ep["record"]) != ep["record_sha256"] or rec["checkpoint"]["sha256"] != ep["checkpoint_sha256"]:', "if False:"),
        ("E1 record bytes (conjunct)", 'if sha(ep["record"]) != ep["record_sha256"] or ', "if "),
        ("E1 record checkpoint sha (conjunct)", ' or rec["checkpoint"]["sha256"] != ep["checkpoint_sha256"]:', ":"),
        ("E1 epoch / config", 'if int(payload.get("epoch", -1)) != int(rec["epoch"]) or any(', "if False and any("),
        ("E1 epoch (conjunct)", 'if int(payload.get("epoch", -1)) != int(rec["epoch"]) or any(', "if any("),
        ("E1 identity", 'if (cfg["method"], cfg["dataset"], int(cfg["seed"])) != (ep["method"], ep["dataset"], int(ep["seed"])):', "if False:"),
        ("E2 feature dim", "if int(d.visual_global.shape[1]) != input_dim:", "if False:"),
        ("E2 rows", "        if len(d) != want:", "        if False:"),
        ("E3 code check", "if not np.issubdtype(a.dtype, np.integer) or a.shape != (n, L) or (a.size and (a.min() < 0 or a.max() > 3)):", "if False:"),
        ("E3 deploy == raw", "        if not np.array_equal(raw, deploy):", "        if False:"),
        ("E3 labels", "if not np.array_equal(np.asarray(labels).astype(np.int64), np.asarray(d.labels).astype(np.int64)):", "if False:"),
        ("strict load", 'model.load_state_dict(payload["model"], strict=True)', 'model.load_state_dict(payload["model"], strict=False)'),
        ("main: output exists", '    if os.path.exists(a.out_dir):\n        raise SystemExit(', '    if False:\n        raise SystemExit('),
        ("main: manifest sha", "if sha(a.manifest) != a.man_sha:", "if False:"),
        ("main: refusal exit 2", "        return 2\n", "        return 0\n"),
    ]],
}

_R = "official/run_not_official.sh"
SUITES["runner"] = {
    "test": "official/tests/test_run_not_official.py",
    "mutants": [(n, _R, o, r) for n, o, r in [
        ("MAN_SHA fill check", '[ "$MAN_SHA" != __FILL__ ] || { echo "[not] MAN_SHA not filled"; exit 3; }', "true"),
        ("3 GPUs", '[ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }', "true"),
        ("distinct GPUs", '[ "${G[0]}" != "${G[1]}" ] && [ "${G[0]}" != "${G[2]}" ] && [ "${G[1]}" != "${G[2]}" ] || { echo "3 distinct GPUs"; exit 2; }',
         "true"),
        ("output root exists", '[ ! -e $OFF ] || { echo "[not] $OFF exists; the stage runs once"; exit 4; }', "true"),
        ("gate: entry", '|| { echo "[not] gate: manifest/files changed"; exit 3; }', "|| true"),
        ("gate: PIN", '|| { echo "[not] gate: PIN broken"; exit 3; }', "|| true"),
        ("static: preflight", '|| { echo "[not] preflight FAILED"; exit 3; }', "|| true"),
        ("plan: preflight", "plan() { gate plan; $PY -B -I $T/not_official_verify.py preflight $MAN $MAN_SHA || exit 3",
         "plan() { gate plan; $PY -B -I $T/not_official_verify.py preflight $MAN $MAN_SHA || true"),
    ]],
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def copy_tree(dst):
    pats = ["*.py", "*.sh", "tests/*.py", "official/*.py", "official/*.sh", "official/*.txt", "official/tests/*.py"]
    n = 0
    for pat in pats:
        for src in sorted(glob.glob(os.path.join(NOT, pat))):
            rel = os.path.relpath(src, NOT)
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(dst, rel)); n += 1
    return n


def run_pytest(tree, test, basetemp, ini):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", GDNA_NATIVE_DNA_BASES="15", CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-c", ini, "--rootdir", os.path.dirname(ini),
                        "--basetemp", basetemp, os.path.join(tree, test)], cwd=tree, env=env, capture_output=True, text=True,
                       timeout=3600)
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    shutil.rmtree(basetemp, ignore_errors=True)
    return p.returncode, tail, p.stdout[-3000:]


def main():
    suite, scratch, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
    if os.path.exists(out) or os.path.exists(scratch):
        sys.exit("output or scratch dir exists")
    if os.path.commonpath([scratch, NOT]) == NOT:
        sys.exit("scratch dir must be outside stageNOT")
    os.makedirs(scratch)
    ini = os.path.join(scratch, "pytest.ini"); open(ini, "w").write("[pytest]\n")
    spec = SUITES[suite]
    for name, fname, old, new in spec["mutants"]:           # every mutation text must occur exactly once BEFORE anything runs
        n = open(os.path.join(NOT, fname)).read().count(old)
        if n != 1:
            sys.exit(f"mutant {name}: text found {n} times in {fname}")
    rec = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)),
           "suite": suite, "test": spec["test"], "test_sha256": sha(os.path.join(NOT, spec["test"])),
           "rule": "unmutated copy rc 0; each mutant rc 1 with 'failed' and no 'error' in the summary line", "mutants": []}
    base = os.path.join(scratch, "base"); rec["copied_files"] = copy_tree(base)
    rc, tail, _ = run_pytest(base, spec["test"], os.path.join(scratch, "bt_base"), ini)
    rec["baseline"] = {"rc": rc, "summary": tail}
    ok = rc == 0 and "passed" in tail and "failed" not in tail and "error" not in tail
    shutil.rmtree(base)
    for i, (name, fname, old, new) in enumerate(spec["mutants"]):
        tree = os.path.join(scratch, f"m{i:02d}"); copy_tree(tree)
        p = os.path.join(tree, fname); s = open(p).read()
        if s.count(old) != 1:
            sys.exit(f"mutant {name}: text found {s.count(old)} times in {fname}")
        open(p, "w").write(s.replace(old, new))
        rc, tail, out_tail = run_pytest(tree, spec["test"], os.path.join(scratch, f"bt_m{i:02d}"), ini)
        detected = rc == 1 and re.search(r"\d+ failed", tail) is not None and "error" not in tail
        rec["mutants"].append({"name": name, "file": fname, "rc": rc, "summary": tail, "detected": detected,
                               **({} if detected else {"output_tail": out_tail})})
        ok &= detected
        shutil.rmtree(tree)
        print(f"{name}: rc={rc} {tail} detected={detected}", flush=True)
    rec["n_detected"] = sum(m["detected"] for m in rec["mutants"]); rec["n_mutants"] = len(rec["mutants"])
    rec["pass"] = bool(ok)
    shutil.rmtree(scratch, ignore_errors=True)
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"baseline": rec["baseline"], "detected": f"{rec['n_detected']}/{rec['n_mutants']}", "pass": rec["pass"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
