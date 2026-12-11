"""D-1 / D-2 mutation battery (same rules as the SRB battery): each mutant disables one whole rule in a COPY of
diag_d1d2.py (DIAG_SRC points at a temporary directory). Detected iff pytest exits 1 with >= 1 FAILED test; the unmutated
copy must pass first. Usage: run_diag_mutants.py --out RESULT.json --basetemp DIR"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
F = "diag_d1d2.py"
FILES = (F, "run_d1d2.sh")
M = {
 "D01_crowd_not_ignored": [("        if int(a.get(\"iscrowd\", 0)) != 0:\n            continue\n", "", 1)],
 "D02_tie_larger_id": [("key = (-float(a[\"area\"]), int(a[\"category_id\"]))", "key = (-float(a[\"area\"]), -int(a[\"category_id\"]))", 1),
                       ("    return None if best is None else best[1]", "    return None if best is None else -best[1]", 1)],
 "D03_missing_id_excluded": [("            raise DiagError(f\"image id {iid} ({p}) missing from instances_{s}.json\")", "            main.append(-1); reason.append(\"no_noncrowd_instance\"); continue", 1)],
 "D04_r64_uses_all_rows": [("cell64, r64_table = r64_map(gm, cid2col)", "cell64, r64_table = r64_map(main, cid2col)", 1)],
 "D05_current_without_eligibility": [("        out[\"D1_O_relevance\"][name] = pair_block(equal, share, je)",
                                      "        out[\"D1_O_relevance\"][name] = pair_block(equal, share, je if name != \"CURRENT_s42_slot1_final_codon\" else judged)", 1)],
 "D06_purity_denominator_filtered": [("code_total = {int(k): int(v) for k, v in zip(*np.unique(gc, return_counts=True))}",
                                      "code_total = {int(k): int(v) for k, v in zip(*np.unique(gc[np.isin(gm, [c for c, _ in order])], return_counts=True))}", 1)],
 "D07_k80_strict": [("if acc >= 0.8 * n_c:", "if acc > 0.8 * n_c:", 1)],
 "D08_entropy_natural_log": [("return float(-(p * np.log2(p)).sum())", "return float(-(p * np.log(p)).sum())", 1)],
 "D09_u1_on_share": [("neg = np.asarray(judged, bool) & ~np.asarray(share, bool)", "neg = np.asarray(judged, bool) & np.asarray(share, bool)", 1)],
 "D10_no_name_check": [("    if names != sorted(o_vocab) or len(set(o_vocab)) != len(o_vocab):\n        raise DiagError(\"instance category names != SR O vocabulary\")\n", "", 1),
                       ("    return {cid: col[name] for cid, name in cats.items()}", "    return {cid: col.get(name, 0) for cid, name in cats.items()}", 1)],
 "D11_always_train_split": [("        images, anns, _ = data[s]", "        images, anns, _ = data[sorted(data)[0]]", 1)],
 "D12_no_label_check": [("    if not np.array_equal(np.asarray(z[\"q_labels\"]).astype(np.int8), axes[\"_labels\"][q]) or \\\n            not np.array_equal(np.asarray(z[\"g_labels\"]).astype(np.int8), axes[\"_labels\"][g]):\n        raise DiagError(\"labels misaligned\")\n", "", 1)],
 "D13_no_noncrowd_counts_as_error": [("        main.append(-1 if c is None else c)", "        if c is None: raise DiagError(\"x\")\n        main.append(c)", 1)],
 "D14_no_production_check": [("    if bad:\n        raise DiagError(f\"SR modules not imported", "    if False:\n        raise DiagError(f\"SR modules not imported", 1)],
 "D15_any_codes_path": [("    if name != CURRENT_NAME or os.path.realpath(path) != os.path.realpath(CURRENT_PATH):", "    if False:", 1)],
 "D16_no_codes_sha": [("    if got != CURRENT_SHA:", "    if False:", 1)],
 "D17_no_sidecar_link": [("    if side.get(\"npz_sha256\") != CURRENT_SHA:", "    if False:", 1)],
 "D18_no_v4_check": [("    if not (v4.get(\"pass\") is True and v4.get(\"arm\") == \"CURRENT\" and v4.get(\"dataset\") == \"coco\" and int(v4.get(\"seed\", -1)) == 42):", "    if False:", 1)],
 "D19_captions_read": [("    axes = AX.build_axes(\"coco\", with_captions=False)", "    axes = AX.build_axes(\"coco\")", 1)],
 "L1_launcher_keeps_sr_src": [("run_d1d2.sh", "env -u PYTHONPATH -u SR_SRC $PY -I", "env -u PYTHONPATH $PY -I", 1)],
 "L2_launcher_keeps_pythonpath": [("run_d1d2.sh", "env -u PYTHONPATH -u SR_SRC $PY -I", "env -u SR_SRC $PY -I", 1)],
 "L3_launcher_no_pins": [("run_d1d2.sh", "sha256sum -c --quiet PINS_D1D2_v2.txt || { echo \"[d1d2] pins broken\"; exit 3; }", "true", 1)],
 "L4_launcher_reuses_out": [("run_d1d2.sh", "[ ! -e $OUT ] || { echo \"[d1d2] $OUT exists; runs once\"; exit 4; }", "true", 1)],
}
def run_tests(src, bt):
    env = {**os.environ, "DIAG_SRC": src, "SR_SRC": os.path.dirname(HERE), "RUN_D1D2": os.path.join(src, "run_d1d2.sh")}; env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests"), f"--basetemp={bt}", "-rf"],
                       cwd=HERE, env=env, capture_output=True, text=True, timeout=600)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    nf = int(m.group(1)) if (m := re.search(r"(\d+) failed", tail)) else 0
    return r.returncode, nf, re.findall(r"^FAILED (\S+)", r.stdout, re.M), tail
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--basetemp", required=True); a = ap.parse_args()
    if os.path.exists(a.out): sys.exit("exists")
    res = {"mutants": {}}
    with tempfile.TemporaryDirectory(dir=a.basetemp) as td:
        b = os.path.join(td, "base"); os.makedirs(b)
        for f in FILES: shutil.copy2(os.path.join(HERE, f), b)
        rc, nf, _, tail = run_tests(b, os.path.join(td, "ptb")); res["baseline"] = {"rc": rc, "tail": tail}
        if rc != 0: json.dump(res, open(a.out, "w"), indent=1); sys.exit("baseline fails")
        for name, edits in M.items():
            d = os.path.join(td, name); os.makedirs(d)
            for f in FILES: shutil.copy2(os.path.join(HERE, f), d)
            ok = True
            for e in edits:
                fn, old, new, cnt = (F, *e) if len(e) == 3 else e
                p = os.path.join(d, fn); s = open(p).read()
                if s.count(old) != cnt: res["mutants"][name] = {"status": "APPLY_FAILED", "file": fn, "found": s.count(old)}; ok = False; break
                open(p, "w").write(s.replace(old, new))
            if ok:
                rc, nf, failed, tail = run_tests(d, os.path.join(td, "pt" + name))
                res["mutants"][name] = {"detected": rc == 1 and nf >= 1, "rc": rc, "failed": nf, "failed_tests": failed, "tail": tail}
            print(name, res["mutants"][name].get("detected", res["mutants"][name].get("status")), flush=True)
    res["n_mutants"] = len(M); res["n_detected"] = sum(1 for v in res["mutants"].values() if v.get("detected"))
    json.dump(res, open(a.out, "w"), indent=1); print(f"detected {res['n_detected']}/{res['n_mutants']}"); sys.exit(0 if res["n_detected"] == len(M) else 1)
if __name__ == "__main__":
    main()
