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
M = {
 "M01_native_rule_gt": [("srb_common.py", "return (z >= 0).astype(np.uint8)", "return (z > 0).astype(np.uint8)", 1)],
 "M02_gt0_rule_ge": [("srb_common.py", "    return (z > 0).astype(np.uint8)", "    return (z >= 0).astype(np.uint8)", 1)],
 "M03_no_finite_checks": [("srb_common.py", 'if not np.isfinite(z).all():\n        raise SRBError("non-finite pre-sign value")', "pass", 2),
                          ("srb_extract.py", "if not np.isfinite(z).all():", "if False:", 1)],
 "M04_accept_dna_baseline": [("srb_score.py", 'if code_kind(loaded[n], n)[0] != "bits":', "if False:", 1)],
 "M05_delta_reversed": [("srb_score.py", "SM.paired_bootstrap(perq[current][k], perq[b][k], n_boot=1000, seed=0)",
                         "SM.paired_bootstrap(perq[b][k], perq[current][k], n_boot=1000, seed=0)", 1)],
 "M06_no_same_population": [("srb_score.py", '    SC.check_same_population(loaded, axes["_paths"], D.DS_ROOT[ds])\n', "", 1)],
 "M07_no_label_check": [("srb_score.py", 'if not np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), axes["_labels"][q]):', "if False:", 1),
                        ("srb_score.py", 'if not np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), axes["_labels"][g]):', "if False:", 1)],
 "M08_no_split_membership": [("srb_common.py", "    opt = set(np.asarray(opt_train_rows).tolist())", "    return True\n    opt = set(np.asarray(opt_train_rows).tolist())", 1)],
 "M09_guard_noop": [("srb_common.py", '    """Refuse a forbidden path. Applied to every file an SRB tool opens."""',
                     '    """Refuse a forbidden path. Applied to every file an SRB tool opens."""\n    return os.path.realpath(str(path))', 1)],
 "M10_no_recorded_sha": [("srb_extract.py", 'if rec not in (None, "pending") and rec != ck_sha:', "if False:", 1)],
 "M11_no_config_check": [("srb_extract.py", 'cfg = check_config(payload.get("config", {}), method)', 'cfg = dict(payload.get("config", {}))', 1)],
 "M12_anchor_step1_uses_native": [("srb_anchor.py", '"1_feature_change_same_rule__new_gt0_vs_old_gt0": flips(gt0, old_bits)',
                                   '"1_feature_change_same_rule__new_gt0_vs_old_gt0": flips(native, old_bits)', 1)],
 "M13_anchor_no_sha": [("srb_anchor.py", 'if old_audit.get("checkpoint_sha256") != new_side.get("checkpoint_sha256"):', "if False:", 1)],
 "M14_regress_same_always": [("srb_regress.py", "def _same(a, b):\n", "def _same(a, b):\n    return True, None\n", 1)],
 "M15_ignore_judged_mask": [("srb_score.py", "pq = SC.per_query_binary(dist, share, judged)", "pq = SC.per_query_binary(dist, share, np.ones_like(judged))", 1)],
 "M16_manifest_no_estar_agreement": [("srb_manifest.py", "if len(set(checks.values())) != 1:", "if False:", 1)],
 "M17_extract_overwrite": [("srb_extract.py", 'if os.path.exists(out) or os.path.exists(os.path.splitext(out)[0] + ".json"):', "if False:", 1)],
 "M18_score_overwrite": [("srb_score.py", "    if os.path.exists(a.out):\n        raise C.SRBError(f\"{a.out} exists; nothing is overwritten\")\n", "", 1)],
 "M19_checkpoint_guard_off": [("srb_common.py", "if not p.startswith(root):", "if False:", 1),
                              ("srb_common.py", 'if "_mscoco_30b_P0s1_seed42_" not in leaf or not os.path.basename(p).startswith("epoch_"):', "if False:", 1)],
 "M20_regress_pass_without_arrays": [("srb_regress.py", '"pass": not diffs and n_arrays > 0', '"pass": not diffs', 1)],
 "M21_manifest_no_same_as_estar": [("srb_manifest.py", "elif last == est:", "elif False:", 1)],
 "M22_no_official_check": [("srb_extract.py", "if set(canon) & official:", "if False:", 1)],
 "M23_anchor_no_stored_bits_check": [("srb_anchor.py", 'if not np.array_equal(gt0, new[f"{side}_bits_gt0"]) or not np.array_equal(native, new[f"{side}_bits"]):', "if False:", 1)],
 "M24_rows_hash_unchecked": [("srb_extract.py", "if sub.get(key) and C.sha_rows(arr) != sub[key]:", "if False:", 1)],
 "R1_runner_no_srb_pins": [("run_srb.sh", 'sha256sum -c --quiet PINS_SRB_s42.txt || { echo "[srb] SRB pins broken"; exit 3; }', "true", 1)],
 "R2_runner_no_sr_pins": [("run_srb.sh", '( cd $S && sha256sum -c --quiet SCORE_PINS_attempt2_20261125.txt ) || { echo "[srb] SR scoring pins broken"; exit 3; }', "true", 1)],
 "R3_runner_reuses_stage_dir": [("run_srb.sh", '[ ! -e $D ] || { echo "[srb] $D exists; each stage runs once"; exit 4; }', "true", 1)],
 "R4_runner_continues_after_failure": [("run_srb.sh", '[ $rc -eq 0 ] || { echo "[srb] stopped at $name (rc $rc); later steps not started"; exit 10; }', "true", 1)],
 "R5_runner_no_output_cap": [("run_srb.sh", "cap() { local lim=$1 used;", "cap() { return 0; local lim=$1 used;", 1)],
 "R6_runner_no_score_precheck": [("run_srb.sh", '|| { echo "[srb] anchor / extract14 outputs incomplete"; exit 13; }', "|| true", 1)],
 "R7_runner_extracts_oh_final_twice": [("run_srb.sh", "for mr in cibhash:estar", "for mr in oh:final cibhash:estar", 1)],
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
        for name, edits in M.items():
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
    res["n_mutants"] = len(M)
    res["n_detected"] = sum(1 for v in res["mutants"].values() if v.get("detected"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"detected {res['n_detected']}/{res['n_mutants']}")
    sys.exit(0 if res["n_detected"] == res["n_mutants"] else 1)


if __name__ == "__main__":
    main()
