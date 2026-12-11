"""NF mutation battery on COPIES (scratchpad): each mutant disables one whole gate / guard condition in a copy of dna_nf;
the copy's tests must FAIL (pytest rc 1 with 'failed' and no collection error). The real folder is never modified.
Modes: observe (record failing tests per mutant) | final (declared markers must appear among the failing tests).
Usage: run_nf_mutants.py --mode observe|final --work DIR --out OUT.json [--markers MARKERS.json]"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FILES = ("nf_common.py", "nf_extract.py", "nf_score.py", "nf_table.py", "nf_manifest.py", "nf_static_check.py", "run_nf.sh")

MUTANTS = {
    "M01_G1_stored": ("nf_score.py", 'if abs(r["label"]["legacy_mAP_at_R"] - stored) > TOL:', "if False:"),
    "M02_G3_population": ("nf_score.py", 'SC.check_same_population(named, axes["_paths"], root)', "pass"),
    "M03_G4_labels_all": ("nf_score.py", "if not np.array_equal(np.asarray(z[f\"{side}_labels\"])", "if False and not np.array_equal(np.asarray(z[f\"{side}_labels\"])"),
    "M04_G4_gallery_side": ("nf_score.py", 'for side, rows in (("q", q), ("g", g)):', 'for side, rows in (("q", q),):'),
    "M05_G6_pack_bits": ("nf_score.py", "if baselines and n_pack_diff == 0:", "if False:"),
    "M06_G7_ours": ("nf_score.py", 'if cross and abs(r["label"]["legacy_mAP_at_R"] - r["label"]["independent_legacy_mAP_at_R"]) > TOL:', "if False:"),
    "M07_G7_baselines": ("nf_score.py", '                if abs(r["label"]["legacy_mAP_at_R"] - r["label"]["independent_legacy_mAP_at_R"]) > TOL:', "                if False:"),
    "M08_G8_size": ("nf_score.py", "if expected_size is not None and (len(q), len(g)) != tuple(expected_size):", "if False:"),
    "M09_G5_valid": ("nf_score.py", "if not (is_valid_batch(qv).all() and is_valid_batch(gv).all()):", "if False:"),
    "M10_pack_order": ("nf_common.py", "return (2 * p[..., 0] + p[..., 1]).astype(np.int8)", "return (p[..., 0] + 2 * p[..., 1]).astype(np.int8)"),
    "M11_guard_dataset": ("nf_common.py", 'if f"_{PARAMS_DS[ds]}_30b_P0s1_seed42_" not in leaf', 'if "_30b_P0s1_seed42_" not in leaf'),
    "M12_config_dataset": ("nf_common.py", "if dsv is None or str(dsv).lower() not in CFG_DATASET[ds]:", "if False:"),
    "M13_train_bound": ("nf_common.py", "if rows.max() >= D.N_TRAIN[ds]:", "if False:"),
    "M14_dup_paths": ("nf_common.py", "if len(set(canon)) != len(canon):", "if False:"),
    "M15_ckpt_sha": ("nf_extract.py", 'ck_raw = C.read_checked(ckpt, e["sha256"], "checkpoint")', 'ck_raw, _ = C.read_observed(ckpt, "checkpoint")'),
    "M16_features_sha": ("nf_extract.py", 'feat_raw = C.read_checked(sub["path"], sub["sha256"], "features")', 'feat_raw, _ = C.read_observed(sub["path"], "features")'),
    "M17_control_compare": ("nf_extract.py", 'return {"arrays_equal": res, "pass": all(res.values())}', 'return {"arrays_equal": res, "pass": True}'),
    "M18_config_check": ("nf_extract.py", 'cfg = N.check_config(payload.get("config", {}), method, ds)', 'cfg = payload.get("config", {})'),
    "M19_existing_output": ("nf_extract.py", 'if os.path.exists(out) or os.path.exists(os.path.splitext(out)[0] + ".json"):', "if False:"),
    "M20_role_dataset": ("nf_extract.py", "if ds not in N.DATASETS:", "if False:"),
    "M21_import_shadow": ("nf_score.py", "if os.path.realpath(m.__file__) != os.path.realpath(os.path.join(root, rel)):", "if False:"),
    "M22_run_placeholder": ("run_nf.sh", 'if [ "$MAN_SHA" = "@MAN_SHA@" ]; then', 'if false; then'),
    "M23_run_existing_out": ("run_nf.sh", 'if [ -e "$OUT" ]; then', "if false; then"),
    "M24_run_manifest_sha": ("run_nf.sh", 'if ! echo "$MAN_SHA  $MAN" | sha256sum -c --quiet - ; then', "if false; then"),
    "M26_G9_files": ("nf_score.py", "if present != sorted(listed):", "if False:"),
    "M27_G9_counts": ("nf_score.py", 'if len(listed) != dsm["expected_counts"]["listed"]:', "if False:"),
    "M28_state_digest": ("nf_extract.py", "if digest_after != digest_before:", "if False:"),
    "M29_G2_digest_flag": ("nf_score.py", 'if not (side.get("state_digest") or {}).get("equal"):', "if False:"),
    "M30_GC_values": ("nf_score.py", "        if a != b:", "        if False:"),
    "M31_GC_missing_row": ("nf_score.py", "if row not in res:", "if False:"),
    "M32_G2_sidecar_keys": ("nf_score.py", "            if side.get(k) != want:", "            if False:"),
    "M33_run_control_score": ("run_nf.sh", '--extract_dir "$OUT/extract" --out "$OUT/score/NF_CONTROL_coco.json" || exit $?',
                              '--extract_dir "$OUT/extract" --out "$OUT/score/NF_CONTROL_coco.json" || true'),
    "M34_run_control_ext": ("run_nf.sh", '--out "$OUT/extract/coco/cibhash_${role}.npz" || exit $?',
                            '--out "$OUT/extract/coco/cibhash_${role}.npz" || true'),
    "M35_run_cap": ("run_nf.sh", 'if [ "$BYTES" -gt "$CAP_BYTES" ]; then', "if false; then"),
    "M36_run_free_disk": ("run_nf.sh", 'if [ -z "$FREE" ] || [ "$FREE" -lt "$MIN_FREE" ]; then', "if false; then"),
    "M37_run_cap_knob": ("run_nf.sh", '[ "$NF_TEST_CAP_BYTES" -lt "$CAP_BYTES" ]', '[ "$NF_TEST_CAP_BYTES" -ge 0 ]'),
    "M38_rows_file_sha": ("nf_extract.py",
                          'opt_rows = np.load(io.BytesIO(C.read_checked(sub["opt_train_rows"], sub["opt_train_rows_file_sha256"], "opt_train_rows")))',
                          'opt_rows = np.load(C.guard_path(sub["opt_train_rows"], "opt_train_rows"))'),
    "M39_table_control": ("nf_table.py", 'if not cj.get("pass") or cj.get("controls_problems") or not cj.get("control"):', "if False:"),
    "M25_run_pin_pre": ("run_nf.sh", 'if ! sha256sum -c --quiet "$PINS"; then echo "[nf] refuse: PIN verify failed before the run"; exit 3; fi',
                        "true"),
}


def make_copy(work, name, mut):
    d = os.path.join(work, name)
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for f in FILES:
        shutil.copy2(os.path.join(HERE, f), os.path.join(d, f))
    shutil.copytree(os.path.join(HERE, "tests"), os.path.join(d, "tests"), ignore=shutil.ignore_patterns("__pycache__"))
    if mut is not None:
        f, old, new = mut
        p = os.path.join(d, f)
        s = open(p).read()
        if s.count(old) != 1:
            raise SystemExit(f"{name}: target occurs {s.count(old)} times in {f} (must be exactly 1)")
        open(p, "w").write(s.replace(old, new, 1))
    return d


def run_tests(d, work, name):
    env = {**os.environ, "NF_SRC": d, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", f"--basetemp={work}/pt_{name}",
                        os.path.join(d, "tests")], capture_output=True, text=True, env=env, timeout=900)
    out = r.stdout + r.stderr
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    failed = sorted(set(re.findall(r"FAILED \S+::(\S+)", out)))
    err = bool(re.search(r"\d+ error", summary[-1] if summary else "")) or "ERROR collecting" in out
    return {"rc": r.returncode, "summary": summary[-1] if summary else out[-300:], "failed_tests": failed, "collection_error": err}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("observe", "final"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--markers", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    res = {"baseline": run_tests(make_copy(a.work, "baseline", None), a.work, "baseline")}
    ok_base = res["baseline"]["rc"] == 0 and not res["baseline"]["failed_tests"]
    markers = json.load(open(a.markers)) if a.mode == "final" else {}
    detected = 0
    for name, mut in MUTANTS.items():
        r = run_tests(make_copy(a.work, name, mut), a.work, name)
        r["detected"] = r["rc"] == 1 and bool(r["failed_tests"]) and not r["collection_error"]
        if a.mode == "final":
            want = markers.get(name, [])
            r["declared"] = want
            r["declared_seen"] = bool(want) and set(want) <= set(r["failed_tests"])
            r["detected"] = r["detected"] and r["declared_seen"]
        detected += r["detected"]
        res[name] = r
        print(f"{name}: rc {r['rc']} detected={r['detected']} failed={r['failed_tests'][:4]}", flush=True)
    summ = {"mode": a.mode, "baseline_pass": ok_base, "n_mutants": len(MUTANTS), "detected": detected, "results": res,
            "tool_sha256": {k: __import__("hashlib").sha256(open(os.path.join(HERE, k), "rb").read()).hexdigest()
                            for k in FILES + ("run_nf_mutants.py",)}}
    json.dump(summ, open(a.out, "w"), indent=1)
    print(f"baseline_pass={ok_base} detected {detected}/{len(MUTANTS)}")
    return 0 if ok_base and detected == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main())
