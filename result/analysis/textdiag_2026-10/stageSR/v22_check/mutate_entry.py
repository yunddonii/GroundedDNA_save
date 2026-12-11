"""Mutation battery for the SR v2.2 entry v2 + train-only adapter (2026-12-11). Run INSIDE run_sandboxed.sh.

Each mutant disables one whole condition in a COPY of the stageSR sources (never the shared tree), then the entry test file (copy)
runs against that copy (SRV22_DIR). A mutant is detected only when its declared target test is reported FAILED and the run has no
collection error. A baseline copy (no mutation) must pass every test first, or the battery stops.
Usage: mutate_entry.py <work dir (must not exist)> <report json (must not exist)>
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.dirname(HERE)
PY = sys.executable
SOURCES = ["sr_score.py", "sr_axes.py", "sr_data.py", "sr_metrics.py", "sr_text.py", "sr_contract_v22.py", "sr_axes_v22.py",
           "sr_score_v22.py", "lexicon_action.txt", "lexicon_place.txt"]
TEST = "test_sr_score_v22_entry.py"

MUTANTS = [
    ("M01_duplicate_out_allowed", "sr_score_v22.py", "    if len(outs) != 1:\n", "    if len(outs) < 1:\n",
     "test_duplicate_out_refused_nothing_written"),
    ("M02_help_accepted", "sr_score_v22.py", "        elif x in FLAG_OPTS:\n",
     "        elif x.startswith(\"-h\") or x.startswith(\"--h\"):\n            i += 1\n            continue\n        elif x in FLAG_OPTS:\n",
     "test_help_without_existing_out_refused_nothing_written"),
    ("M03_no_preexistence_check", "sr_score_v22.py", "        if os.path.lexists(p):\n            raise EntryRefused",
     "        if False:\n            raise EntryRefused", "test_existing_output_refused_before_scoring"),
    ("M04_failure_continues_to_sidecar", "sr_score_v22.py", "    if rc != 0:\n        if _claim_untouched():",
     "    if False:\n        if _claim_untouched():", "test_crash_after_write_no_sidecar_out_kept"),
    ("M05_no_dataset_check", "sr_score_v22.py", "    if res.get(\"dataset\") != ds:\n", "    if False:\n",
     "test_wrong_dataset_no_sidecar"),
    ("M06_no_inode_check", "sr_score_v22.py",
     "        if (s.st_dev, s.st_ino) != claim or os.fstat(fd).st_nlink < 1 or not stat.S_ISREG(s.st_mode) or s.st_size == 0:\n",
     "        if False:\n",
     "test_replaced_out_inode_no_sidecar"),
    ("M07_no_perquery_check", "sr_score_v22.py",
     "        if not (os.path.lexists(perq) and stat.S_ISREG(os.lstat(perq).st_mode)):\n"
     "            problems.append(\"perquery file missing or not a regular file\")\n"
     "        elif os.lstat(perq).st_mtime_ns < st0.st_mtime_ns:\n"
     "            problems.append(\"perquery file is older than the claim\")\n", "        pass\n",
     "test_missing_perquery_no_sidecar"),
    ("M08_claim_not_removed", "sr_score_v22.py", "        if _claim_untouched():\n            os.unlink(out)\n",
     "        if _claim_untouched():\n            pass\n", "test_argparse_error_no_sidecar_claim_removed"),
    ("M09_adapter_not_installed", "sr_score_v22.py", "    AV.install()\n", "    pass\n", "test_success_sidecar_bound"),
    ("M10_admission_sha_unchecked", "sr_axes_v22.py", "    if got != a[\"sha256\"]:\n", "    if False:\n",
     "test_admission_refuses_wrong_sha"),
    ("M11_evidence_unchecked", "sr_axes_v22.py", "        if _sha(ep) != want:\n", "        if False:\n",
     "test_admission_refuses_changed_evidence"),
    ("M12_split_paths_not_trapped", "sr_axes_v22.py", "    D._split_paths = _official_trap\n", "    pass\n",
     "test_official_readers_trapped_after_install"),
    ("M13_builder_matrix_changed", "sr_axes_v22.py", "            axes[g] = {\"M\": lab[:, idx].astype(bool),",
     "            axes[g] = {\"M\": lab[:, idx[::-1]].astype(bool),", "test_builder_axes_equal_frozen_with_stubbed_overlap"),
    ("M14_sidecar_overwrites", "sr_score_v22.py", "        os.link(tmp, side)\n", "        os.replace(tmp, side)\n",
     "test_sidecar_never_overwrites_a_racing_file"),
]


def make_copy(dst):
    os.makedirs(os.path.join(dst, "v22_check"))
    for f in SOURCES:
        shutil.copy2(os.path.join(SR, f), os.path.join(dst, f))
    shutil.copy2(os.path.join(HERE, TEST), os.path.join(dst, "v22_check", TEST))


def run_tests(copy_dir, bt):
    env = dict(os.environ, SRV22_DIR=copy_dir)
    r = subprocess.run([PY, "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rA", f"--basetemp={bt}", "-k", "not coco",
                        os.path.join(copy_dir, "v22_check", TEST)], capture_output=True, text=True, env=env, timeout=1200)
    failed = sorted(set(re.findall(r"^FAILED \S+::(\w+)", r.stdout, re.M)))
    errors = re.findall(r"^ERROR ", r.stdout, re.M)
    summary = [x for x in r.stdout.splitlines() if re.search(r"\d+ (passed|failed)", x)][-1:]
    return {"rc": r.returncode, "failed": failed, "n_error_lines": len(errors), "summary": summary}


def main():
    work, report = sys.argv[1], sys.argv[2]
    assert not os.path.lexists(work) and not os.path.lexists(report)
    os.makedirs(work)
    res = {"sources_sha256": {}, "baseline": None, "mutants": {}}
    import hashlib
    for f in SOURCES + [os.path.join("v22_check", TEST)]:
        p = os.path.join(SR, f) if not f.startswith("v22_check") else os.path.join(HERE, TEST)
        res["sources_sha256"][f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    base = os.path.join(work, "baseline")
    make_copy(base)
    res["baseline"] = run_tests(base, os.path.join(work, "bt_baseline"))
    ok_base = res["baseline"]["rc"] == 0 and not res["baseline"]["failed"] and res["baseline"]["n_error_lines"] == 0
    if ok_base:
        for mid, fn, old, new, target in MUTANTS:
            d = os.path.join(work, mid)
            make_copy(d)
            p = os.path.join(d, fn)
            s = open(p).read()
            n = s.count(old)
            if n != 1:
                res["mutants"][mid] = {"applied": False, "count": n, "detected": False}
                continue
            with open(p, "w") as f:
                f.write(s.replace(old, new))
            r = run_tests(d, os.path.join(work, "bt_" + mid))
            r.update(applied=True, target=target, detected=(target in r["failed"] and r["n_error_lines"] == 0 and r["rc"] == 1))
            res["mutants"][mid] = r
    res["baseline_pass"] = ok_base
    res["detected"] = sum(1 for v in res["mutants"].values() if v.get("detected"))
    res["total"] = len(MUTANTS)
    with open(report, "x") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"baseline_pass": ok_base, "detected": res["detected"], "total": res["total"]}))
    sys.exit(0 if ok_base and res["detected"] == res["total"] else 1)


if __name__ == "__main__":
    main()
