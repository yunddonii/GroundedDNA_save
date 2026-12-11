"""T2C mutation battery (2026-11-29). Each mutant disables ONE whole rule / gate / verdict condition in a COPY of stageT2C (out/ not
copied; the shared tree is never edited) and runs the copy's tests (T2C_DIR=<copy>). DETECTED only when pytest exits 1 with >= 1 failed
test, no collection error, and (final mode) the declared marker test among the failures. The unmutated copy must pass first.
Not covered here (real checkpoint only, exercised by the cleared run's first entry CURRENT_coco): the extraction-main gates in
t2c_extract.main (manifest / identity / population / wrapper final / state digest), and t2c_static_check.py (run on the real manifest).
Usage: run_t2c_mutants.py observe|final OUT.json"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

T = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TMP_ROOT = "/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad"
MUTANTS = [
    # rules
    ("fewer than two active refused", "t2c_rules.py", "    if (fin.sum(1) < 2).any():", "    if False:"),
    ("Euclidean d2 (sqrt)", "t2c_rules.py", "    d2 = np.sqrt(np.maximum(d[r, k2], 0.0))", "    d2 = np.maximum(d[r, k2], 0.0)"),
    ("W weight numerator d2", "t2c_rules.py", "w1 = np.where(s > 0, d2 / np.where(s > 0, s, 1.0), 1.0)",
     "w1 = np.where(s > 0, d1 / np.where(s > 0, s, 1.0), 1.0)"),
    ("W weight zero-distance fallback 1", "t2c_rules.py", "w1 = np.where(s > 0, d2 / np.where(s > 0, s, 1.0), 1.0)",
     "w1 = np.where(s > 0, d2 / np.where(s > 0, s, 1.0), 0.5)"),
    ("random excludes k1", "t2c_rules.py", "    pool = act[act != int(k1)]", "    pool = act"),
    ("random seed has SIDE", "t2c_rules.py", "[DSID[ds], BASEID[base], SIDE[side], int(draw), int(row), int(m)]",
     "[DSID[ds], BASEID[base], int(draw), int(row), int(m)]"),
    ("gate k1 = assigned index", "t2c_rules.py", 'gates["k1_equals_assigned_index"] &= bool(np.array_equal(k1, idx[:, m].cpu().numpy()))',
     'gates["k1_equals_assigned_index"] &= True'),
    ("gate K1 raw = hooked raw", "t2c_rules.py", 'gates["k1_raw_equals_hooked_raw"] &= bool(torch.equal(b1, hooked_raw[:, m].to(torch.int64)))',
     'gates["k1_raw_equals_hooked_raw"] &= True'),
    ("gate STE token", "t2c_rules.py", 'gates["ste_k1_equals_recorded_st"] &= bool(torch.equal(x1, st[:, m, :]))',
     'gates["ste_k1_equals_recorded_st"] &= True'),
    ("linearity measured", "t2c_rules.py",
     '            lin = (ld - (w1d.view(-1, 1, 1) * l1d + (1.0 - w1d).view(-1, 1, 1) * lbd)).abs().max()',
     "            lin = torch.zeros(())"),
    ("global slot copied", "t2c_rules.py", "    for r in RULES:\n        raw[r][:, :3] = g0", "    for r in RULES:\n        pass"),
    ("W mixes with the 2nd codeword", "t2c_rules.py", 'raw["W"][:, 3 * m:3 * m + 3], lw, lw32 = mixed(w1, C2, o2["logits"])',
     'raw["W"][:, 3 * m:3 * m + 3], lw, lw32 = mixed(w1, C1, o1["logits"])'),
    # scorer
    ("near = Hamming <= 1", "t2c_score.py", '"near": pair_counts(hd <= 1, share, judged)', '"near": pair_counts(hd == 0, share, judged)'),
    ("precision denominator", "t2c_score.py", '    P = c["tp"] / h if h > 0 else None', '    P = c["tp"] / c["sh"] if c["sh"] > 0 else None'),
    ("U1 denominator", "t2c_score.py", '    U = c["hu"] / c["un"] if c["un"] > 0 else None', '    U = c["hu"] / c["j"] if c["j"] > 0 else None'),
    ("gate BIOG(K1) = SR dna", "t2c_score.py",
     'gates[f"{s} BIOG(K1 raw) = SR {s}_dna"] = bool(np.array_equal(finals[s]["K1"], ref[f"{s}_dna"].astype(np.int8)))',
     'gates[f"{s} BIOG(K1 raw) = SR {s}_dna"] = True'),
    ("gate K1 legacy", "t2c_score.py", 'gates["K1 legacy mAP@R = V4 stored"] = abs(k1["label"]["legacy_mAP_at_R"] - e["legacy_mAP_at_R"]) <= LEGACY_TOL',
     'gates["K1 legacy mAP@R = V4 stored"] = True'),
    ("gate K1 A AP", "t2c_score.py", 'gates[f"K1 A {n} AP = stored"] = abs(k1["A"][n]["ap"] - stored["A"][n]["ap"]) <= AP_TOL',
     'gates[f"K1 A {n} AP = stored"] = True'),
    ("gate K1 B AP", "t2c_score.py", 'gates[f"K1 B {key} AP = stored"] = abs(v - stored["B"][key]["ap"]) <= AP_TOL',
     'gates[f"K1 B {key} AP = stored"] = True'),
    ("gate K1 pair counts", "t2c_score.py", '        gates[f"K1 exact pair counts slot{m}/{ax} = stored"] = (\n',
     '        gates[f"K1 exact pair counts slot{m}/{ax} = stored"] = True or (\n'),
    ("gate gallery labels", "t2c_score.py",
     'gates["gallery labels = annotation"] = bool(np.array_equal(ex["g_labels"].astype(np.int8), axes["_labels"][g]))',
     'gates["gallery labels = annotation"] = True'),
    ("gate population and order", "t2c_score.py",
     '    SS.check_same_population({"sr_attempt2": ref, "t2c": pop}, axes["_paths"], root)',
     '    pass'),
    ("gate scorer imports pinned", "t2c_score.py", '    gates["scorer imported sources all pinned with the same sha"] = not up_s',
     '    gates["scorer imported sources all pinned with the same sha"] = True'),
    ("gate extraction imports pinned", "t2c_score.py",
     '    gates["extraction imported sources all pinned with the same sha"] = bool(side.get("imported_sources")) and not up_x',
     '    gates["extraction imported sources all pinned with the same sha"] = True'),
    # verdict
    ("M1 needs h axes", "t2c_verdict.py", '    it["M1"] = n1 >= h', '    it["M1"] = n1 >= 1'),
    ("M2 item", "t2c_verdict.py", '    it["M2"] = n2 >= h', '    it["M2"] = True'),
    ("G1 hi < 0", "t2c_verdict.py", "        elif g1 < 0:\n            g1_bad = True", "        elif False:\n            g1_bad = True"),
    ("G1 NA -> NE", "t2c_verdict.py", '    it["G1"] = NE if g1_na else (not g1_bad)', '    it["G1"] = (not g1_bad)'),
    ("G2 guard", "t2c_verdict.py", '    it["G2"] = NE if (lx is None or lk is None) else (lx >= lk - GUARD)', '    it["G2"] = True'),
    ("G3 hi < 0", "t2c_verdict.py", "        elif g3 < 0:\n            g3_bad = True", "        elif False:\n            g3_bad = True"),
    ("O-p not judged", "t2c_verdict.py", 'AXES = {"coco": ("O", "A", "L"),', 'AXES = {"coco": ("O", "O-p", "A", "L"),'),
    ("COCO and NUS both required", "t2c_verdict.py", '        ok = all(judged[ds]["pass"] for ds in JUDGED)', '        ok = judged["coco"]["pass"]'),
    ("Flickr not judged", "t2c_verdict.py", 'JUDGED = ("coco", "nus")', 'JUDGED = ("coco", "nus", "flickr")'),
    ("verdict refuses failing records", "t2c_verdict.py", '            if j.get("pass") is not True or j.get("base") != b or j.get("dataset") != ds:',
     "            if False:"),
    # runner
    ("runner 5-slot env", "run_t2c.sh", "GDNA_NUM_SEMANTIC_PARTS=5 ", ""),
    ("runner manifest sha check", "run_t2c.sh",
     '[ "$(sha256sum $MAN | cut -d\' \' -f1)" = "$MAN_SHA" ] || { echo "[t2c] manifest sha differs from MAN_SHA"; exit 5; }', "true"),
    ("runner PIN after", "run_t2c.sh", '( cd $T && sha256sum -c --quiet PINS_T2C.txt ) || { echo "[t2c] pins changed during the run"; exit 12; }', "true"),
    ("runner usage check", "run_t2c.sh", '[ $# -eq 1 ] && { [ "$MODE" = smoke ] || [ "$MODE" = main ]; } || { echo "usage: run_t2c.sh smoke|main"; exit 2; }', "true"),
    ("runner POSTBIO_DUMP unset at extract", "run_t2c.sh",
     "timeout --kill-after=60 3600 env -u PYTHONPATH -u POSTBIO_DUMP", "timeout --kill-after=60 3600 env -u PYTHONPATH"),
    ("runner CURRENT_coco first", "run_t2c.sh", 'ALL="CURRENT_coco CURRENT_nus CURRENT_flickr CPD_coco CPD_nus CPD_flickr"',
     'ALL="CPD_coco CURRENT_coco CURRENT_nus CURRENT_flickr CPD_nus CPD_flickr"'),
    ("runner smoke is CURRENT_coco only", "run_t2c.sh", 'then OUT=$T/out/smoke1; ENTRIES="CURRENT_coco"; else', 'then OUT=$T/out/smoke1; ENTRIES=$ALL; else'),
    ("main requires a smoke record", "run_t2c.sh", "sys.exit(0 if ok else 1)\" 2>/dev/null", "sys.exit(0)\" 2>/dev/null"),
    ("smoke record must match the PIN", "run_t2c.sh", "r.get('pins_sha256') == '$PIN_SHA' and ", ""),
    ("smoke record must match the runner", "run_t2c.sh", " and r.get('runner_sha256') == '$RUN_SHA'", ""),
    ("runner passes the real preflight rc", "run_t2c.sh", "maq_preflight_check.py --rc $rc", "maq_preflight_check.py --rc 3"),
    # builder
    ("pins builder requires MAN_SHA match", "make_t2c_pins.py", "    if not mm or mm.group(1) != ms:", "    if False:"),
]


def run_tests(d, base):
    env = dict(os.environ, T2C_DIR=d, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", "--basetemp", os.path.join(base, "pt"),
                        os.path.join(d, "tests", "test_t2c.py")], capture_output=True, text=True, env=env, timeout=1800)
    failed = re.findall(r"^FAILED \S+::(\S+)", r.stdout, re.M)
    collection = "error" in (r.stdout.strip().splitlines() or [""])[-1] and "failed" not in (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1], failed, collection


def main(argv):
    if len(argv) != 3 or argv[1] not in ("observe", "final") or os.path.exists(argv[2]):
        print(__doc__)
        return 2
    mode = argv[1]
    expect = json.load(open(os.path.join(T, "MUTANT_EXPECT_T2C.json"))) if mode == "final" else {}
    res = {"mode": mode, "mutants": []}
    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
        b = os.path.join(tmp, "base", "stageT2C")
        shutil.copytree(T, b, ignore=shutil.ignore_patterns("out", "__pycache__", "mutants_*", "static"))
        rc, tail, failed, coll = run_tests(b, os.path.join(tmp, "base"))
        res["baseline"] = {"rc": rc, "tail": tail, "pass": rc == 0}
        print("baseline", rc, tail, flush=True)
        if rc != 0:
            json.dump(res, open(argv[2], "w"), indent=1)
            return 1
        for i, (name, f, old, new) in enumerate(MUTANTS):
            d = os.path.join(tmp, f"m{i:02d}", "stageT2C")
            shutil.copytree(b, d, ignore=shutil.ignore_patterns("__pycache__"))
            p = os.path.join(d, f)
            s = open(p).read()
            n = s.count(old)
            if n == 0:
                res["mutants"].append({"name": name, "file": f, "status": "NOT_APPLIED"})
                print("NOT_APPLIED", name, flush=True)
                continue
            open(p, "w").write(s.replace(old, new))
            rc, tail, failed, coll = run_tests(d, os.path.join(tmp, f"m{i:02d}"))
            det = rc == 1 and len(failed) >= 1 and not coll
            marker = expect.get(name)
            if mode == "final":
                det = det and marker is not None and marker in failed
            rec = {"name": name, "file": f, "occurrences": n, "rc": rc, "tail": tail, "failed": failed, "marker": marker,
                   "status": "DETECTED" if det else "MISSED"}
            res["mutants"].append(rec)
            print(rec["status"], name, rc, tail, failed[:3], flush=True)
            shutil.rmtree(os.path.join(tmp, f"m{i:02d}"), ignore_errors=True)
    res["detected"] = sum(m["status"] == "DETECTED" for m in res["mutants"])
    res["total"] = len(MUTANTS)
    json.dump(res, open(argv[2], "w"), indent=1)
    print(f"{res['detected']}/{res['total']} detected")
    return 0 if res["detected"] == res["total"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
