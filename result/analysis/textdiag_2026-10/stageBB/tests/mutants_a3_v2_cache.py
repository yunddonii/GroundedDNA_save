"""(2026-11-25, stage BB near fix) Mutation battery for tests/test_a3_v2_cache_paths.py: each mutant is a COPY of the fixed a3_v2.py (the
reviewed near_fix_20261125/a3_v2.patched.py) in a temporary directory with ONE whole condition disabled; the test runs with
A3_UNDER_TEST pointing at the copy. The real files are never edited."""
import os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.dirname(HERE); PY = sys.executable
SRC = os.path.join(BB, "near_fix_20261125", "a3_v2.patched.py")
MUT = [
    ("always_open_cache", "    if not extra_rows:\n        return None, None\n", ""),
    ("prefix_extra_rows_not_refused", '''    if os.path.isfile(meta) and json.load(open(meta)).get("visual_input") == "clip_prefix_l10":''', "    if False:"),
    ("extra_rows_kept_fp16", "            vts.append(torch.from_numpy(np.asarray(vt_np[r], dtype=np.float32)))", "            vts.append(torch.from_numpy(np.asarray(vt_np[r], dtype=np.float16)))"),
    ("extra_rows_indexed_by_k", "            r = cache_rows[k]\n", "            r = k\n"),
    ("validation_rows_from_cache", "        if k < n_val:\n            s = tr[idx[k]]", "        if False:\n            s = tr[idx[k]]"),
    ("main_keeps_unconditional_load", "    vt_np, vg_np = direct_cache_arrays(cache, extra_rows)     # (2026-11-25) None, None unless extra rows exist\n",
     '    vt_np = np.load(os.path.join(cache, "visual_tokens.f16.npy"), mmap_mode="r"); vg_np = None\n'),
]
ok = True
with tempfile.TemporaryDirectory() as td:
    def run(path):
        env = dict(os.environ, A3_UNDER_TEST=path); env.pop("PYTHONPATH", None)
        p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "test_a3_v2_cache_paths.py")],
                           env=env, capture_output=True, text=True, timeout=600, cwd=BB)
        return p.returncode, ([l for l in p.stdout.splitlines() if l.strip()] or [""])[-1]
    base = os.path.join(td, "base.py"); shutil.copy(SRC, base)
    rc, t = run(base); print("baseline", rc, t); ok &= rc == 0
    for name, a, b in MUT:
        s = open(SRC).read(); assert s.count(a) == 1, (name, s.count(a))
        p = os.path.join(td, name + ".py"); open(p, "w").write(s.replace(a, b))
        rc, t = run(p); det = rc != 0; ok &= det
        print(name, rc, "DETECTED" if det else "MISSED", t)
print("ALL_DETECTED" if ok else "BATTERY_FAILED"); sys.exit(0 if ok else 1)
