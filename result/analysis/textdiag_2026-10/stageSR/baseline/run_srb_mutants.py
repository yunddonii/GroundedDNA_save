"""SRB mutation battery: each mutant disables ONE whole safeguard in a COPY of the srb_*.py files (temporary directory,
SRB_SRC points there); the real files are never modified. A mutant is DETECTED iff pytest exits 1 with >= 1 FAILED test
(an 'error' alone does not count). The unmutated copy must pass first (the harness must be able to pass and to fail).
Usage: run_srb_mutants.py --out RESULT.json [--basetemp DIR]"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
def off(f, cond, cnt=1):
    """Disable a whole condition: 'if <cond>:' -> 'if False:'."""
    return (f, f"if {cond}:", "if False:", cnt)


M = {
 # --- srb_common
 "M01_native_rule_gt": [("srb_common.py", "return (z >= 0).astype(np.uint8)", "return (z > 0).astype(np.uint8)", 1)],
 "M02_gt0_rule_ge": [("srb_common.py", "    return (z > 0).astype(np.uint8)", "    return (z >= 0).astype(np.uint8)", 1)],
 "M03_no_finite_checks": [("srb_common.py", 'if not np.isfinite(z).all():\n        raise SRBError("non-finite pre-sign value")', "pass", 2),
                          off("srb_extract.py", "not np.isfinite(z).all()")],
 "M08_no_split_membership": [("srb_common.py", "    opt = set(np.asarray(opt_train_rows).tolist())", "    return True\n    opt = set(np.asarray(opt_train_rows).tolist())", 1)],
 "M09_guard_noop": [("srb_common.py", '    """Refuse a forbidden path. Applied to every file an SRB tool opens."""',
                     '    """Refuse a forbidden path. Applied to every file an SRB tool opens."""\n    return os.path.realpath(str(path))', 1)],
 "M19_checkpoint_guard_off": [off("srb_common.py", "not p.startswith(root)"),
                              off("srb_common.py", '"_mscoco_30b_P0s1_seed42_" not in leaf or not os.path.basename(p).startswith("epoch_")')],
 "N01_read_checked_no_compare": [off("srb_common.py", "got != expected")],
 "N02_read_checked_accepts_missing": [off("srb_common.py", "not isinstance(expected, str) or not HEX64.fullmatch(expected)")],
 "N03_no_identity_check": [("srb_common.py", '    if bad:\n        raise SRBError(f"substitute-feature identity mismatch', '    if False:\n        raise SRBError(f"substitute-feature identity mismatch', 1)],
 "N04_no_production_modules": [("srb_common.py", '    if bad:\n        raise SRBError(f"SR modules not imported', '    if False:\n        raise SRBError(f"SR modules not imported', 1)],
 "N05_no_row_count_checks": [off("srb_common.py", "n_expected is not None and len(image_ids) != n_expected"),
                             off("srb_extract.py", "len(image_ids) != n")],
 # --- srb_extract
 "M10_record_ignored": [("srb_extract.py", '    if rec not in (None, "pending"):\n        ck_raw = C.read_checked(ckpt, rec, "checkpoint")',
                         '    if False:\n        ck_raw = C.read_checked(ckpt, rec, "checkpoint")', 1)],
 "M11_no_config_check": [("srb_extract.py", 'cfg = check_config(payload.get("config", {}), method)', 'cfg = dict(payload.get("config", {}))', 1)],
 "M17_extract_overwrite": [off("srb_extract.py", 'os.path.exists(out) or os.path.exists(os.path.splitext(out)[0] + ".json")')],
 "M22_no_official_check": [off("srb_extract.py", "set(canon) & official")],
 "M24_rows_hash_unchecked": [off("srb_extract.py", "C.sha_rows(arr) != sub[key]")],
 "N06_manifest_hashes_optional": [off("srb_extract.py", "not isinstance(sub.get(k), str) or not C.HEX64.fullmatch(sub[k])")],
 "N07_pilot_identity_not_required": [off("srb_extract.py", "(method, role) != PILOT and expect_features_sha is None")],
 "N08_feature_expectation_ignored": [("srb_extract.py", "    if expect_features_sha is None:\n        feat_raw, feat_sha", "    if True:\n        feat_raw, feat_sha", 1)],
 "N09_no_feature_shape_dtype": [off("srb_extract.py", "feats.shape != (n, C.D_IN) or feats.dtype != np.float16")],
 "N10_no_declared_identity": [off("srb_extract.py", 'sub.get("declared_identity") is not None and sub["declared_identity"] != ident')],
 # --- srb_anchor
 "M12_anchor_step1_uses_native": [("srb_anchor.py", "**flips(gt0, old_bits),", "**flips(native, old_bits),", 1)],
 "M13_anchor_no_ckpt_sha": [off("srb_anchor.py", 'old_audit.get("checkpoint_sha256") != new_side.get("checkpoint_sha256")')],
 "M23_anchor_no_stored_bits_check": [off("srb_anchor.py", 'not np.array_equal(gt0, new[f"{side}_bits_gt0"]) or not np.array_equal(native, new[f"{side}_bits"])')],
 "N12_anchor_new_unlinked": [("srb_anchor.py", 'C.read_checked(new_path, new_side.get("npz_sha256"), "new npz (sidecar npz_sha256)")', 'C.read_observed(new_path, "new")[0]', 1)],
 "N13_anchor_old_unlinked": [("srb_anchor.py", 'C.read_checked(old_path, old_audit.get("output_sha256"), "old npz (audit output_sha256)")', 'C.read_observed(old_path, "old")[0]', 1)],
 "N14_anchor_no_array_checks": [("srb_anchor.py", "    check_arrays(new, old)\n", "", 1)],
 # --- srb_regress
 "M14_regress_same_always": [("srb_regress.py", "def _same(a, b):\n", "def _same(a, b):\n    return True, None\n", 1)],
 "N15_required_missing_ignored": [("srb_regress.py", 'diffs.append(f"perquery {k}: required key missing from the reference")', "pass", 1)],
 "N16_extra_key_ignored": [("srb_regress.py", 'diffs.append(f"perquery {k}: unexpected key in the reference")', "pass", 1)],
 "N17_pass_without_count": [("srb_regress.py", '"pass": not diffs and compared == len(req) and compared > 0', '"pass": not diffs', 1)],
 "N18_no_na_mask_check": [off("srb_regress.py", "not np.array_equal(np.isnan(a), np.isnan(b))")],
 "N19_no_record_listing": [off("srb_regress.py", 'f"{json_sha}  {os.path.basename(json_path)}" not in rec_lines')],
 "N20_perq_not_own": [off("srb_regress.py", 'os.path.realpath(perq_path) != os.path.realpath(os.path.splitext(json_path)[0] + "_perquery.npz")')],
 "N21_no_dataset_check": [off("srb_regress.py", 'ref.get("dataset") != "coco"')],
 "N22_no_input_sha_check": [off("srb_regress.py", '(ref.get("inputs", {}).get(name) or {}).get("sha256") != codes_sha')],
 "N23_mixed_pair_allowed": [off("srb_regress.py", 'set(ref.get("models", {})) != {k.split("::", 1)[0] for k in perq}')],
 "N24_values_not_reproduced_ok": [off("srb_regress.py", "int(v.size) != n or (n and float(np.mean(v)) != val)")],
 "N25_array_diff_not_reported": [("srb_regress.py", "        maxa = max(maxa, d)\n", "", 1)],
 # --- srb_score
 "M04_accept_dna_baseline": [off("srb_score.py", 'code_kind(loaded[n], n)[0] != "bits"')],
 "M05_delta_reversed": [("srb_score.py", "SM.paired_bootstrap(perq[current][k], perq[b][k], n_boot=1000, seed=0)",
                         "SM.paired_bootstrap(perq[b][k], perq[current][k], n_boot=1000, seed=0)", 1)],
 "M06_no_same_population": [("srb_score.py", '    SC.check_same_population(loaded, axes["_paths"], D.DS_ROOT[ds])\n', "", 1)],
 "M07_no_label_check": [off("srb_score.py", 'not np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), axes["_labels"][q])'),
                        off("srb_score.py", 'not np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), axes["_labels"][g])')],
 "M15_ignore_judged_mask": [("srb_score.py", "pq = SC.per_query_binary(dist, share, judged)", "pq = SC.per_query_binary(dist, share, np.ones_like(judged))", 1)],
 "M18_score_overwrite": [off("srb_score.py", "os.path.exists(a.out)")],
 "N26_no_alphabet_check": [off("srb_score.py", "not np.isin(a, alphabet).all()")],
 "N27_no_width_check": [off("srb_score.py", "a.ndim != 2 or a.shape[1] != width")],
 "N28_no_row_count_check": [off("srb_score.py", 'f"{side}_paths" not in z or a.shape[0] != len(z[f"{side}_paths"])')],
 # --- srb_manifest
 "M16_manifest_no_estar_agreement": [off("srb_manifest.py", "len(set(checks.values())) != 1")],
 "M21_manifest_no_same_as_estar": [("srb_manifest.py", "elif last == est:", "elif False:", 1)],
 # --- srb_stage
 "S01_record_npz_unlinked": [off("srb_stage.py", 's.get("npz_sha256") != h')],
 "S02_record_roster_unchecked": [("srb_stage.py", "        if present != sorted(ROSTER14):\n", "        if False:\n", 1)],
 "S03_record_features_unchecked": [off("srb_stage.py", 'features_sha is not None and s.get("features_sha256") != features_sha')],
 "S04_regress_pass_unchecked": [off("srb_stage.py", 'not os.path.isfile(r) or jload(r).get("pass") is not True'),
                                off("srb_stage.py", 'stage == "regress" and rec.get("pass") is not True')],
 "S05_no_stale_check": [off("srb_stage.py", 'rec.get("pins_sha256") != cur')],
 "S06_no_output_hash_check": [off("srb_stage.py", "not os.path.isfile(fp) or sha(fp) != h")],
 "S07_check_roster_unchecked": [off("srb_stage.py", 'rec.get("roster") != ROSTER14 or present != sorted(ROSTER14)')],
 "S08_no_stage_name_check": [off("srb_stage.py", 'rec.get("stage") != stage')],
 "S09_anchor_json_unlinked": [off("srb_stage.py", '(jload(a).get("inputs", {}).get("new") or {}).get("sha256") != o[PILOT + ".npz"]')],
 "N29_regress_cli_old_field": [("srb_regress.py", '("pass", "n_differences", "max_abs_diff_scalars", "max_abs_diff_arrays",\n                                          "perquery_required", "perquery_arrays_compared")', '("pass", "n_differences", "max_abs_diff", "perquery_arrays_compared")', 1)],
 "S10_check_outputs_set_unchecked": [off("srb_stage.py", "not isinstance(outs, dict) or set(outs) != REQUIRED_OUTPUTS[stage]")],
 # --- run_srb.sh
 "R1_runner_no_pins": [("run_srb.sh", 'sha256sum -c --quiet $PINS || { echo "[srb] SRB pins broken"; exit 3; }', "true", 1)],
 "R2_runner_keeps_env": [("run_srb.sh", "env -u PYTHONPATH -u SR_SRC $PY -I", "env $PY -I", 1)],
 "R3_runner_reuses_stage_dir": [("run_srb.sh", '[ ! -e $D ] || { echo "[srb] $D exists; each stage runs once"; exit 4; }', "true", 1)],
 "R4_runner_continues_after_failure": [("run_srb.sh", '[ $rc -eq 0 ] || { echo "[srb] stopped at $name (rc $rc); later steps not started"; exit 10; }', "true", 1)],
 "R5_runner_no_output_cap": [("run_srb.sh", "cap() { local lim=$1 used;", "cap() { return 0; local lim=$1 used;", 1)],
 "R6_extract14_without_records": [("run_srb.sh", '|| { echo "[srb] extract14 needs valid anchor + regress completion records"; exit 13; }', "|| true", 1)],
 "R7_score_without_records": [("run_srb.sh", '|| { echo "[srb] score needs valid anchor + regress + extract14 completion records"; exit 13; }', "|| true", 1)],
 "R8_no_completion_records": [("run_srb.sh", "    complete ;;", "    true ;;", 2), ("run_srb.sh", "    complete --features_sha $FEAT ;;", "    true ;;", 1)],
 "R9_extract14_without_pilot_identity": [("run_srb.sh", " --expect_features_sha $FEAT", "", 1)],
 "R10_record_refusal_ignored": [("run_srb.sh", '|| { echo "[srb] completion record refused (see $D/record.log); no COMPLETE.json written"; exit 14; }', "|| true", 1)],
}


def run_tests(src, basetemp):
    env = {**os.environ, "SRB_SRC": src, "SR_SRC": os.path.dirname(HERE), "OMP_NUM_THREADS": "4", "RUN_SRB": os.path.join(src, "run_srb.sh")}
    env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests"), f"--basetemp={basetemp}",
                        "-rf"], cwd=HERE, env=env, capture_output=True, text=True, timeout=900)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    failed = re.findall(r"^FAILED (\S+)", r.stdout, re.M)
    nfail = int(m.group(1)) if (m := re.search(r"(\d+) failed", tail)) else 0
    nerr = int(m.group(1)) if (m := re.search(r"(\d+) error", tail)) else 0
    return r.returncode, nfail, nerr, failed, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--basetemp", required=True)
    ap.add_argument("--only", default=None, help="regex: run only matching mutants (baseline always runs)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists")
    files = [f for f in os.listdir(HERE) if f.startswith("srb_") and f.endswith(".py")] + ["run_srb.sh"]
    res = {"files": sorted(files), "mutants": {}}
    with tempfile.TemporaryDirectory(dir=a.basetemp) as td:
        base = os.path.join(td, "base")
        os.makedirs(base)
        for f in files:
            shutil.copy2(os.path.join(HERE, f), base)
        rc, nf, ne, failed, tail = run_tests(base, os.path.join(td, "pt_base"))
        res["baseline"] = {"rc": rc, "failed": nf, "errors": ne, "tail": tail}
        if rc != 0:
            json.dump(res, open(a.out, "w"), indent=1)
            sys.exit("baseline copy does not pass; battery not run")
        sel = {n: e for n, e in M.items() if a.only is None or re.search(a.only, n)}
        res["only"] = a.only
        for name, edits in sel.items():
            d = os.path.join(td, name)
            os.makedirs(d)
            for f in files:
                shutil.copy2(os.path.join(HERE, f), d)
            for f, old, new, cnt in edits:
                p = os.path.join(d, f)
                s = open(p).read()
                if s.count(old) != cnt:
                    res["mutants"][name] = {"status": "APPLY_FAILED", "file": f, "found": s.count(old)}
                    break
                open(p, "w").write(s.replace(old, new))
            else:
                rc, nf, ne, failed, tail = run_tests(d, os.path.join(td, "pt_" + name))
                res["mutants"][name] = {"detected": rc == 1 and nf >= 1, "rc": rc, "failed": nf, "errors": ne,
                                        "failed_tests": failed, "tail": tail}
            print(name, res["mutants"][name].get("detected", res["mutants"][name].get("status")), flush=True)
    res["n_mutants"] = len(sel)
    res["n_detected"] = sum(1 for v in res["mutants"].values() if v.get("detected"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"detected {res['n_detected']}/{res['n_mutants']}")
    sys.exit(0 if res["n_detected"] == res["n_mutants"] else 1)


if __name__ == "__main__":
    main()
