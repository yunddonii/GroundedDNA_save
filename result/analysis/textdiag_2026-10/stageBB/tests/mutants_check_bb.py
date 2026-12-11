"""(2026-11-25, stage BB) Mutation battery for tests/test_check_bb.py: each mutant is a COPY of check_bb.py / fz_oldcache_control.py placed
in a temporary stageBB-like directory (tests copied beside it); the real files are never edited."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.dirname(HERE); PY = sys.executable
MUT = [
    # the whole presence condition off = the pre-fix behaviour (presence items gone AND the dependent checks silently skipped)
    ("presence_not_required", "check_bb.py", [('    return {f"{label}: target run dir exists exactly once ({nt} found)": nt == 1,\n            f"{label}: CPD reference run dir {reftag} exists exactly once ({nr} found)": nr == 1}', '    return {}'),
                                              ('    ok["smoke: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)', '    pass'),
                                              ('        ok[f"{tag}: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)', '        pass')], None),
    ("positional_cli", "check_bb.py", '        g.add_argument(opt, choices=sorted(ARMVAL), metavar="ARM")', '        g.add_argument(opt.lstrip("-"), nargs="?", choices=sorted(ARMVAL))'),
    ("sidecar_optional", "fz_oldcache_control.py", '    if not os.path.isfile(rt):\n        raise SystemExit(f"refusing: runtime sidecar missing: {rt}")', '    if False:\n        raise SystemExit("x")'),
    ("control_sidecar_copied_from_source", "fz_oldcache_control.py", "    return RS.write_checkpoint_metadata(dst_ckpt,",
     "    shutil.copy2(source_ckpt + '.runtime.json', dst_ckpt + '.runtime.json'); return None and RS.write_checkpoint_metadata(dst_ckpt,"),
    ("sidecar_epoch_unchecked", "fz_oldcache_control.py", "    if m_ep is None or int(rtj.get(\"checkpoint_epoch_zero_based\", -1)) != int(m_ep.group(1)):", "    if False:"),
]
def run(d):
    env = dict(os.environ); env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(d, "tests", "test_check_bb.py"),
                        os.path.join(d, "tests", "test_fz_control_sidecar.py")], env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, ([l for l in p.stdout.splitlines() if l.strip()] or [""])[-1]
ok = True
with tempfile.TemporaryDirectory() as td:
    def tree(name):
        d = os.path.join(td, name); os.makedirs(os.path.join(d, "tests"))
        for f in ("check_bb.py", "fz_oldcache_control.py"):
            shutil.copy(os.path.join(BB, f), os.path.join(d, f))
        for t in ("test_check_bb.py", "test_fz_control_sidecar.py"):
            shutil.copy(os.path.join(HERE, t), os.path.join(d, "tests", t))
        return d
    rc, t = run(tree("base")); print("baseline", rc, t); ok &= rc == 0
    for name, f, a, b in MUT:
        d = tree(name); s = open(os.path.join(d, f)).read()
        for x, y in (a if isinstance(a, list) else [(a, b)]):
            assert s.count(x) == 1, name; s = s.replace(x, y)
        open(os.path.join(d, f), "w").write(s); rc, t = run(d); det = rc != 0; ok &= det
        print(name, rc, "DETECTED" if det else "MISSED", t)
print("ALL_DETECTED" if ok else "BATTERY_FAILED"); sys.exit(0 if ok else 1)
