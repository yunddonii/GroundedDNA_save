"""TCX scoring mutation battery (2026-11-28): each mutant disables ONE whole condition in a COPY of stageTCX/score (out/ not copied); the
copy's tests run with TCXSCORE_DIR=<copy>. DETECTED only when pytest exits 1 with >= 1 failed test and no collection error; the unmutated
copy must pass first. Usage: run_tcxscore_mutants.py OUT.json"""
import json, os, re, shutil, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
MUTANTS = [
    ("verify n_query", "tcxsr_check.py", '"n_query_equal_entry": side.get("n_query") == e["n_query"],', '"n_query_equal_entry": True,'),
    ("verify n_gallery", "tcxsr_check.py", '"n_gallery_equal_entry": side.get("n_gallery") == e["n_gallery"],', '"n_gallery_equal_entry": True,'),
    ("verify dataset", "tcxsr_check.py", '"dataset_equal_entry": str(side.get("dataset", "")).lower().startswith({"coco": "ms", "nus": "nus", "flickr": "flickr"}[e["dataset"]]),', '"dataset_equal_entry": True,'),
    ("verify compat", "tcxsr_check.py", '"legacy_vs_compat": v_leg is not None and v_cmp is not None and abs(v_leg - v_cmp) <= TOL,', '"legacy_vs_compat": True,'),
    ("verify ctrl arrays", "tcxsr_check.py", '        gate["ctrl_arrays_equal_attempt2"] = ok', '        gate["ctrl_arrays_equal_attempt2"] = True'),
    ("table nus own axes", "tcx_table.py", '"nus": (("slot1", "object"), ("slot4", "scene")),', '"nus": (("slot1", "object"), ("slot2", "scene")),'),
    ("verdict up3", "tcx_verdict.py", "    return None not in v and all(x > 0 for x in v)", "    return None not in v and any(x > 0 for x in v)"),
    ("verdict B2", "tcx_verdict.py", '    it["B2"] = NE if any(None in per_axis[k]["E1"] for k in axes) else not any(down3(per_axis[k]["E1"]) for k in axes)', '    it["B2"] = True'),
    ("verdict C1 NA", "tcx_verdict.py", '    it["C1"] = NE if any(None in per_axis[k]["U1"] for k in axes) else not any(up3(per_axis[k]["U1"]) for k in axes)', '    it["C1"] = not any(up3(per_axis[k]["U1"]) for k in axes)'),
    ("verdict C2", "tcx_verdict.py", '''else not any(all(m == "▼" for m in per_axis[k]["ap_marks"]) for k in axes)''', "else True"),
    ("verdict C3 guard", "tcx_verdict.py", '        it["C3"] = mt >= mb - GUARD_MAP', '        it["C3"] = True'),
    ("verdict C3 verify", "tcx_verdict.py", '            x = None if not v or v.get("pass") is not True else (v.get("values") or {}).get("legacy_in_extraction")', '            x = (v.get("values") or {}).get("legacy_in_extraction")'),
    ("verdict C4 support", "tcx_verdict.py", '    if any(n == 0 for arm in cc for _, n in cc[arm]):', '    if False:'),
    ("verdict C4 base zero", "tcx_verdict.py", '            it["C4"], ratio = (st == 0), None', '            it["C4"], ratio = True, None'),
    ("verdict C4 ratio", "tcx_verdict.py", '            it["C4"] = ratio <= COLL_MAX', '            it["C4"] = True'),
    ("verdict flickr judged", "tcx_verdict.py", 'JUDGED = ("coco", "nus")', 'JUDGED = ("coco", "nus", "flickr")'),
    ("runner env", "run_tcxscore.sh", "GDNA_NUM_SEMANTIC_PARTS=5 ", ""),
    ("runner placeholder", "run_tcxscore.sh", '[ "$MAN_SHA" != "@MAN_SHA""@" ] || { echo "[tcxscore] manifest sha placeholder not filled"; exit 2; }', ''),
    ("usage run dir", "run_tcxscore.sh", '--run "$epd" --ckpt "model_state_dict.pth"', '--run "$(dirname "$(dirname "$epd")")" --ckpt "epoch_ckpt/$E3/model_state_dict.pth"'),
    ("cap compare", "tcx_output_cap.py", "    ok = not miss and t <= a.cap", "    ok = not miss"),
    ("cap missing", "tcx_output_cap.py", "    ok = not miss and t <= a.cap", "    ok = t <= a.cap"),
    ("runner D-a cap", "run_tcxscore.sh", '--cap 209715200', '--cap 3221225472'),
    ("args check", "tcxsr_check.py", '            bad.append(f"{k} changed")', '            pass'),
]


def run_tests(d, base):
    env = dict(os.environ, TCXSCORE_DIR=d); env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", os.path.join(base, "pt"), os.path.join(d, "tests", "test_tcxscore.py")],
                       capture_output=True, text=True, env=env, timeout=900)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1]


def main(argv):
    if len(argv) != 2 or os.path.exists(argv[1]):
        print(__doc__); return 2
    res = {"mutants": []}
    with tempfile.TemporaryDirectory(dir="/tmp/claude-1003") as tmp:
        b = os.path.join(tmp, "base", "score"); shutil.copytree(H, b, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*"))
        rc, tail = run_tests(b, os.path.join(tmp, "base")); res["baseline"] = {"rc": rc, "tail": tail, "pass": rc == 0}; print("baseline", rc, tail)
        for i, (name, f, old, new) in enumerate(MUTANTS):
            d = os.path.join(tmp, f"m{i:02d}", "score"); shutil.copytree(H, d, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*"))
            p = os.path.join(d, f); s = open(p).read(); n = s.count(old)
            if n != 1:
                res["mutants"].append({"name": name, "applied": False, "count": n, "detected": False}); print("[NOT APPLIED]", name, n); continue
            open(p, "w").write(s.replace(old, new)); assert open(p).read() != s
            rc, tail = run_tests(d, os.path.join(tmp, f"m{i:02d}"))
            det = rc == 1 and re.search(r"\b\d+ failed\b", tail) is not None and "error" not in tail
            res["mutants"].append({"name": name, "file": f, "applied": True, "rc": rc, "tail": tail, "detected": det})
            print(f"[{'DETECTED' if det else 'MISSED'}] {name}: rc {rc} {tail}")
    nd = sum(m["detected"] for m in res["mutants"]); res["summary"] = f"{nd}/{len(MUTANTS)} detected; baseline {'pass' if res['baseline']['pass'] else 'FAIL'}"
    print(res["summary"]); json.dump(res, open(argv[1], "w"), indent=1)
    return 0 if res["baseline"]["pass"] and nd == len(MUTANTS) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
