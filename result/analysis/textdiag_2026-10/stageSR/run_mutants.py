"""V6 mutant battery: each mutant edits a COPY of the stageSR modules in a temporary directory (the real files are never
touched; their sha256 is checked before and after) and runs the real tests/ with SR_SRC pointing at the copy.
A mutant is DETECTED when pytest exits non-zero AND the declared failure markers (observed in a first run) appear.
Usage: run_mutants.py --observe   (print failing test ids per mutant)
       run_mutants.py --expect MUTANT_EXPECT.json --out mutants_result.json
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"

# (file, exact old text, new text) -- each mutant disables the whole condition it targets
MUTANTS = {
    "a_tie_aware_to_stable": ("sr_metrics.py",
                              "    starts = np.flatnonzero(np.r_[True, d_sorted[1:] != d_sorted[:-1]])\n    t = np.diff(np.r_[starts, d_sorted.size])",
                              "    starts = np.arange(d_sorted.size)\n    t = np.diff(np.r_[starts, d_sorted.size])"),
    "b_mask_not_restricting_ranking": ("sr_metrics.py",
                                       "        dist, rel = dist[judged], rel[judged]\n    n = dist.size\n    n_rel = int(rel.sum())",
                                       "        rel = rel & judged\n    n = dist.size\n    n_rel = int(rel.sum())"),
    "c_query_in_gallery_allowed": ("sr_score.py",
                                   '    assert not (set(q.tolist()) & set(g.tolist())), "query rows appear in the gallery"',
                                   "    pass"),
    "d_lexicon_from_validation": ("build_lexicons.py",
                                  "    if source == \"opt_train\":\n        rows = opt",
                                  "    if source == \"opt_train\":\n        rows = np.setdiff1d(np.arange(len(ids)), opt)"),
    "e_t1_term_zero_over_zero": ("sr_metrics.py",
                                 "    return np.where(t > 1, r * (r - 1) / np.maximum(t * (t - 1), 1.0), 0.0)",
                                 "    return r * (r - 1) / (t * (t - 1))"),
    # follow-up audit 2026-11-25 (S1 / S2 / V4)
    "f_mode_check_bypassed": ("sr_codes.py",
                              "    if mode != REQUIRED_MODE:\n        raise WrapperError(f\"postbio_score.py MODE is {mode!r}, not {REQUIRED_MODE!r}\")",
                              "    pass"),
    "g_order_check_bypassed": ("sr_score.py",
                               "            if a != b:\n",
                               "            if sorted(a) != sorted(b):\n"),
    "h_bootstrap_truncation": ("sr_metrics.py",
                               "    if len(a) != len(b):\n        raise ValueError(f\"paired_bootstrap: length mismatch {len(a)} != {len(b)}\")\n",
                               ""),
    "i_v4_tolerance_loosened": ("v4_check.py", "TOL = 1e-9", "TOL = 1e-6"),
    # identity audit 2026-11-25 (S3 / S4): each disables one whole check of sr_preflight.py
    "j_args_check_off": ("sr_preflight.py",
                         '                             (os.path.join(e["epoch_dir"], "args.txt"), "args_sha256", "args.txt"),\n', ""),
    "k_runtime_check_off": ("sr_preflight.py",
                            '                             (ck + ".runtime.json", "runtime_sha256", "runtime sidecar"),\n', ""),
    "l_config_check_off": ("sr_preflight.py",
                           '\n                             (os.path.join(e["run_dir"], "config.pt"), "config_sha256", "run config.pt")',
                           ""),
    "m_checkpoint_check_off": ("sr_preflight.py",
                               '    for path, key, label in ((ck, "checkpoint_sha256", "checkpoint"),\n                             (',
                               '    for path, key, label in (('),
    "n_stored_check_off": ("sr_preflight.py",
                           "        if not r or _sha_or_none(r) != e.get(\"stored_record_sha256\"):\n            bad.append(f\"stored reference record changed or missing: {r}\")",
                           "        pass"),
    "o_pinned_files_off": ("sr_preflight.py",
                           "        if _sha_or_none(path) != h:\n            bad.append(f\"pinned file changed or missing: {path}\")",
                           "        pass"),
    "p_launcher_self_off": ("sr_preflight.py",
                            "    if _sha_or_none(launcher) != pins.get(\"launcher_sha256\"):\n        bad.append(f\"launcher hash differs from the pin: {launcher}\")",
                            "    pass"),
    "q_helper_self_off": ("sr_preflight.py",
                          "    if _sha_or_none(os.path.abspath(__file__)) != pins.get(\"helper_sha256\"):\n        bad.append(\"preflight helper hash differs from the pin\")",
                          "    pass"),
    "r_pins_file_off": ("sr_preflight.py",
                        "    if not p or _sha_or_none(p) != rec.get(\"sha256\"):",
                        "    if not p:"),
    "s_count_check_off": ("sr_preflight.py",
                          "    if len(ents) != len(EXPECTED):\n        bad.append(f\"entry count {len(ents)} != {len(EXPECTED)}\")",
                          "    pass"),
    "t_duplicate_check_off": ("sr_preflight.py",
                              "    if dup:\n        bad.append(f\"duplicate entry {dup}\")", "    pass"),
    "u_set_check_off": ("sr_preflight.py", "    if set(keys) != EXPECTED:", "    if False:"),
    "v_duplicate_output_off": ("sr_preflight.py",
                               "    if len(set(outs)) != len(outs):\n        bad.append(\"duplicate output path\")", "    pass"),
    "w_problem_check_off": ("sr_preflight.py",
                            "        if \"problem\" in e:\n            bad.append(f\"entry problem {e.get('arm')} {e.get('dataset')} {e.get('seed')}: {e['problem']}\")",
                            "        pass"),
    # path incident 2026-11-25: canonicalisation removed (raw absolute vs relative), root check removed
    "y_canonicalisation_removed": ("sr_score.py", "    if not os.path.isabs(p):\n        return p\n", "    return p\n"),
    "z_root_check_removed": ("sr_score.py",
                             "    if not p.startswith(root + \"/\"):\n        raise PopulationError(f\"absolute path outside the dataset root {root}: {p}\")",
                             "    pass"),
    "x_unpinned_import_off": ("v4_check.py",
                              '    items["imported_sources_pinned"] = pinned is not None and not unpinned',
                              '    items["imported_sources_pinned"] = True'),
}


def sha_tree():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.sh")) +
                    glob.glob(os.path.join(HERE, "tests", "*.py"))):
        with open(p, "rb") as f:
            out[os.path.relpath(p, HERE)] = hashlib.sha256(f.read()).hexdigest()
    return out


def run_one(name, spec, tmp):
    fname, old, new = spec
    for p in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.txt")) + \
            glob.glob(os.path.join(HERE, "*.json")) + glob.glob(os.path.join(HERE, "*.sh")):
        shutil.copy2(p, tmp)
    path = os.path.join(tmp, fname)
    src = open(path).read()
    assert src.count(old) == 1, (name, src.count(old))
    open(path, "w").write(src.replace(old, new))
    env = dict(os.environ, SR_SRC=tmp, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", os.path.join(HERE, "tests")],
                       cwd=tmp, env=env, capture_output=True, text=True, timeout=1800)
    failed = sorted(set(re.findall(r"^FAILED (\S+)", r.stdout, flags=re.M)))
    return r.returncode, failed, r.stdout[-3000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observe", action="store_true")
    ap.add_argument("--expect")
    ap.add_argument("--out")
    ap.add_argument("--only", default=None, help="comma-separated mutant names (observe a subset; prints the output tail)")
    a = ap.parse_args()
    before = sha_tree()
    res = {}
    only = set(a.only.split(",")) if a.only else None
    if only is not None:
        assert a.observe and only <= set(MUTANTS), "--only is for --observe and must name known mutants"
    for name, spec in MUTANTS.items():
        if only is not None and name not in only:
            continue
        with tempfile.TemporaryDirectory(prefix=f"srmut_{name}_") as tmp:
            rc, failed, tail = run_one(name, spec, tmp)
        if only is not None:
            print(tail)
        res[name] = {"rc": rc, "failed": failed}
        print(f"[{name}] rc={rc} failed={len(failed)}", flush=True)
        for f in failed:
            print("   ", f)
    after = sha_tree()
    assert before == after, "a real stageSR file changed during the mutant battery"
    if a.observe:
        return
    exp = json.load(open(a.expect))
    ok = True
    for name, r in res.items():
        markers = exp[name]
        det = r["rc"] != 0 and all(any(f.endswith(m) for f in r["failed"]) for m in markers)
        r["expected_markers"] = markers
        r["detected"] = det
        ok &= det
    res["_all_detected"] = ok
    res["_real_files_unchanged"] = True
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("ALL DETECTED" if ok else "NOT ALL DETECTED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
