"""(2026-11-30, T2CT scoring) focused mutation check for tests/test_t2score.py: each mutant disables one WHOLE new or changed condition of
the T2 scoring tools (t2sr_check / t2sr_manifest / t2_near / t2_table / t2_verdict / run_t2score.sh) in a COPY of stageT2CT/score (never the
real directory). DETECTED = pytest rc != 0 with 'N failed' in the last line and no 'error'. Basetemp outside the copy, removed after each
run; >= 40 GiB free to start. Run 1 (25 mutants, 22/25: three test gaps) is kept as mutants_t2score_run1.json + run_t2score_mutants_run1.py.txt.
Usage: run_t2score_mutants.py WORKDIR OUT_JSON"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
WORK, OUT = sys.argv[1], sys.argv[2]
CK, MB, NR, TB, VD, RN = "t2sr_check.py", "t2sr_manifest.py", "t2_near.py", "t2_table.py", "t2_verdict.py", "run_t2score.sh"
M = [
    ("check: stored_code_gate not a stored kind", CK, 'STORED = ("attempt2_code_gate", "stored_code_gate")', 'STORED = ("attempt2_code_gate",)'),
    ("check: mix rule off", CK, '    if "mix_expected" not in e or arg_value(e["args"], "codon_input_mix") != e["mix_expected"]:\n', "    if False:\n"),
    ("check: stored arrays gate always true", CK, '        gate["stored_arrays_equal"] = ok\n', '        gate["stored_arrays_equal"] = True\n'),
    ("check: stored legacy gate always true", CK, '        gate["stored_legacy_equal"] = v_leg is not None and abs(v_leg - ref["legacy_mAP_at_R"]) <= TOL\n',
     '        gate["stored_legacy_equal"] = True\n'),
    ("check: report compare becomes a gate", CK, '        report["report_only_vs_attempt2_current"] = {"equal": ok, "detail": why}',
     '        report["report_only_vs_attempt2_current"] = {"equal": ok, "detail": why}; gate["report_equal"] = ok'),
    ("check: report code change not refused", CK, '    if rc is not None and sha(rc["code"]) != rc["code_sha256"]:\n        bad.append("report-only comparison code changed")',
     '    if False:\n        bad.append("report-only comparison code changed")'),
    ("check: unknown kind accepted", CK, '        bad.append(f"unknown reference kind {ref.get(\'kind\')!r}")', "        pass"),
    ("check: static stored pins off", CK, '                    bad.append(f"stored reference {path_k}: PIN sha differs from the manifest")', "                    pass"),
    ("manifest: mix expectation off", MB, "    if got != mix:\n", "    if False:\n"),
    ("manifest: TCX code sha off", MB, '                        if sha(c["path"]) != c["sha256"]:\n', "                        if False:\n"),
    ("manifest: G-reuse sha off", MB, "    if sha(greuse) != greuse_sha:\n", "    if False:\n"),
    ("manifest: CPDB not gated", MB, '                        x["reference"] = stored_ref("stored_code_gate", c["path"], os.path.splitext(c["path"])[0] + ".json",',
     '                        x["reference"] = stored_ref("new_run", c["path"], os.path.splitext(c["path"])[0] + ".json",'),
    ("manifest: report compare at every endpoint", MB, '                        if a == "CURB" and ep == P:\n', '                        if a == "CURB":\n'),
    ("near: exact-count gate off", NR, '            gates[f"{n} {k} exact counts = sr_score stored supports"] = sp is not None and exact_matches(ex, sp)\n',
     '            gates[f"{n} {k} exact counts = sr_score stored supports"] = True\n'),
    ("near: input identity gate off", NR, '    gates["code files = the sr_score JSON\'s recorded inputs (path and sha)"] = all(\n',
     '    gates["code files = the sr_score JSON\'s recorded inputs (path and sha)"] = True or all(\n'),
    ("near: Hamming <= 1 replaced by <= 2", NR, "TS.pair_counts(hd <= 1, share, judged)", "TS.pair_counts(hd <= 2, share, judged)"),
    ("table: near pass not required", TB, '                if n.get("pass") is not True or n.get("t2") != f"{t2}_s{s}" or n.get("base") != f"{base}_s{s}":',
     '                if n.get("t2") != f"{t2}_s{s}" or n.get("base") != f"{base}_s{s}":'),
    ("table: near score identity off", TB, '                if n["score"][1] != _sha(score_path(score_dir, ds, s, t2, base)):', "                if False:"),
    ("verdict: B2n off", VD, '        it["B2n"] = NE if any(None in per_axis[k]["near_E1"] for k in axes) else not any(down3(per_axis[k]["near_E1"]) for k in axes)',
     '        it["B2n"] = True'),
    ("verdict: C1n off", VD, '        it["C1n"] = NE if any(None in per_axis[k]["near_U1"] for k in axes) else not any(up3(per_axis[k]["near_U1"]) for k in axes)',
     '        it["C1n"] = True'),
    ("verdict: B1n threshold 1", VD, '        it["B1n"] = n_ne1 >= h', '        it["B1n"] = n_ne1 >= 1'),
    ("verdict: nap ignores C2-C4", VD, '        res["nap_pass"] = all(it[k] is True for k in ("B1n", "B2n", "C1n", "C2", "C3", "C4"))',
     '        res["nap_pass"] = all(it[k] is True for k in ("B1n", "B2n", "C1n"))'),
    ("verdict: require_near not enforced", VD, '    if require_near and not near:\n', "    if False:\n"),
    ("runner: verdicts without --require_near", RN, '--prefix T2_TABLE_CUR --require_near \\', '--prefix T2_TABLE_CUR \\'),
    ("runner: CPDB compat without --expect", RN, 'if ref["kind"] in ("attempt2_code_gate", "stored_code_gate") else "-"', 'if ref["kind"] == "attempt2_code_gate" else "-"'),
    ("runner: CPD verdict ignores its stream status", RN, "if [ $fail_CPD -eq 0 ]; then\n", "if true; then\n"),
    ("runner: a failed stream exits 0", RN, '[ $src -eq 0 ] || { echo "[t2score] at least one stream failed (its family has no verdict)"; exit 20; }\n', ""),
]
if os.path.exists(WORK) or os.path.exists(WORK.rstrip("/") + "_pt") or os.path.exists(OUT):
    sys.exit("WORKDIR, its basetemp or OUT exists")
_st = os.statvfs(os.path.dirname(WORK.rstrip("/")))
if _st.f_bavail * _st.f_frsize / 2 ** 30 < 40:
    sys.exit("less than 40 GiB free; not starting")
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("out", "__pycache__", "PINS_*"))
files = sorted({m[1] for m in M})
base = {f: open(os.path.join(WORK, f)).read() for f in files}
env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "8",
       "T2SCORE_DIR": WORK}
BT = WORK.rstrip("/") + "_pt"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(stop_first):
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", BT] + (["-x"] if stop_first else []) + ["tests/test_t2score.py"]
    r = subprocess.run(cmd, cwd=WORK, env=env, capture_output=True, text=True, timeout=1800)
    shutil.rmtree(BT, ignore_errors=True)
    t = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, (t[-1] if t else "")


tested = {f: sha(os.path.join(WORK, f)) for f in files + ["tests/test_t2score.py"]}
assert all(tested[f] == sha(os.path.join(SRC, f)) for f in tested), "the copy differs from the source"
for name, f, old, new in M:
    assert base[f].count(old) == 1, (name, base[f].count(old))
rc0, t0 = run(False)
res = {"tested_sha256": tested, "baseline": {"rc": rc0, "tail": t0}, "mutants": []}
assert rc0 == 0 and "failed" not in t0 and "error" not in t0, ("baseline must pass", t0)
for name, f, old, new in M:
    open(os.path.join(WORK, f), "w").write(base[f].replace(old, new))
    rc, t = run(True)
    open(os.path.join(WORK, f), "w").write(base[f])
    assert sha(os.path.join(WORK, f)) == tested[f], "restore failed"
    det = rc != 0 and bool(re.search(r"\d+ failed", t)) and "error" not in t
    res["mutants"].append({"name": name, "file": f, "rc": rc, "tail": t, "detected": det})
    print(f"{name:50s} rc={rc} detected={det} :: {t}", flush=True)
res["detected"] = sum(m["detected"] for m in res["mutants"])
res["total"] = len(res["mutants"])
json.dump(res, open(OUT, "x"), indent=1)
print(f"DETECTED {res['detected']}/{res['total']}")
sys.exit(0 if res["detected"] == res["total"] else 1)
