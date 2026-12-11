"""(2026-11-25, stage BB; audit 06:33 item 5) Mutation battery for tests/test_check_bb_args.py. Each mutant disables ONE whole condition
of check_bb.run_location / args_ok in a COPY placed in a temporary stageBB-like directory (the superseded checker and the test copied
beside it); the real files are never edited. A mutant counts as detected only when the focused tests fail."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.dirname(HERE); PY = sys.executable
MUT = [
    ("location_checks_off", '    probs += pa + pb', '    pass'),
    ("missing_key_unchecked", '        if k not in a:', '        if False:'),
    ("date_format_unchecked", '    if not (isinstance(date, str) and re.fullmatch(r"\\d{6}", date)):', '    if False:'),
    ("tag_unchecked", '    if a.get("tag") != repr([tag]):', '    if False:'),
    ("root_unchecked", '    if os.path.normpath(os.path.dirname(rd)) != os.path.normpath(R):', '    if False:'),
    ("dirname_unchecked", '''        p.append(f"{who}: directory name {base!r} is not '<date {date}>+<segment>{end}'")''', '        pass'),
    ("save_result_unchecked", '    if a.get("save_result_path") != rd:', '    if False:'),
    ("log_model_paths_unchecked", '        if a.get(k) != rd + "/":', '        if False:'),
    ("segment_not_compared", '    if sa is not None and sb is not None and sa != sb:', '    if False:'),
    ("settings_not_compared", '        if va != vb:\n            probs.append(f"{k}: arm {va!r} vs CPD {vb!r}")', '        if False:\n            pass'),
    ("pfx_path_unchecked", '''            if va is None or vb is None or not va.replace("_pfx10", "", 1) == vb or "_pfx10" not in va:''', '            if False:'),
    ("arm_flag_unchecked", '            if va != ARMVAL[arm][k]:', '            if False:'),
]


def run(d):
    env = dict(os.environ); env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(d, "tests", "test_check_bb_args.py")],
                       env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, ([l for l in p.stdout.splitlines() if l.strip()] or [""])[-1]


ok = True
with tempfile.TemporaryDirectory() as td:
    def tree(name):
        d = os.path.join(td, name); os.makedirs(os.path.join(d, "tests"))
        for f in ("check_bb.py", "check_bb_d2b73085_superseded.py"):
            shutil.copy(os.path.join(BB, f), os.path.join(d, f))
        shutil.copy(os.path.join(HERE, "test_check_bb_args.py"), os.path.join(d, "tests", "test_check_bb_args.py"))
        return d
    rc, t = run(tree("base")); print("baseline", rc, t); ok &= rc == 0
    for name, a, b in MUT:
        d = tree(name); s = open(os.path.join(d, "check_bb.py")).read()
        assert s.count(a) == 1, (name, s.count(a)); s = s.replace(a, b)
        open(os.path.join(d, "check_bb.py"), "w").write(s); rc, t = run(d); det = rc != 0; ok &= det
        print(name, rc, "DETECTED" if det else "MISSED", t)
print("ALL_DETECTED" if ok else "BATTERY_FAILED"); sys.exit(0 if ok else 1)
