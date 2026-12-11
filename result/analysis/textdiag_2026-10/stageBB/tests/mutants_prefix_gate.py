"""(2026-11-25, stage BB) Mutation battery for test_prefix_gate.py + test_prefix_identity.py: each mutant is a COPY of build_prefix_cache.py with one whole
condition changed; the tests must fail on every mutant and pass on the unmodified copy. The real builder is never edited."""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), "build_prefix_cache.py")
TESTS = [os.path.join(HERE, "test_prefix_gate.py"), os.path.join(HERE, "test_prefix_identity.py")]; PY = sys.executable
MUTANTS = [
    ("gate_on_rounded_values", 'p1 = all(min(s["res_min"], s["den_min"], s["glob_min"]) >= COS_MIN for s in stats["views"].values())',
     'p1 = all(round(min(s["res_min"], s["den_min"], s["glob_min"]), 6) >= COS_MIN for s in stats["views"].values())'),
    ("nonfinite_not_recorded", '        stats["nonfinite"].append(f"batch {batch}: {name}")\n        return False',
     '        return True'),
    ("p2_ignored_in_verdict", '"pass": bool(p0 and p1 and p2 and p3)', '"pass": bool(p0 and p1 and p3)'),
    ("finalise_despite_failure", '    if not verdict["pass"]:\n        json.dump(', '    if False:\n        json.dump('),
    ("load_by_model_name", "model = CLIPModel.from_pretrained(snap, local_files_only=True)",
     'model = CLIPModel.from_pretrained(str(hf["checkpoint"]), local_files_only=True)'),
    ("weight_hash_unchecked", '    if wsha != str(hf["model_weight_sha256"]):\n        raise', '    if False:\n        raise'),
    ("snapshot_link_unchecked", '    if not os.path.exists(wlink) or os.path.realpath(wlink) != wfile:', '    if not os.path.exists(wlink):'),
    ("missing_field_tolerated", 'if not isinstance(hf, dict) or any(k not in hf or hf[k] in (None, "") for k in need):', 'if not isinstance(hf, dict):'),
    ("nan_absorbed_into_minimum", '    if all(bool(torch.isfinite(t).all()) for t in (cr, cd, cg)):', '    if True:'),
]


def run(path):
    env = dict(os.environ, BUILDER_PATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=""); env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS], env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, ([l for l in p.stdout.splitlines() if l.strip()] or [""])[-1]


def main():
    src = open(SRC).read(); ok = True
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "build_prefix_cache.py"); shutil.copy(SRC, base)
        rc, tail = run(base); print(f"baseline rc={rc} {tail}"); ok &= rc == 0
        for name, a, b in MUTANTS:
            assert src.count(a) == 1, f"{name}: anchor found {src.count(a)} times"
            mp = os.path.join(td, f"m_{name}.py"); open(mp, "w").write(src.replace(a, b))
            rc, tail = run(mp); det = rc != 0; ok &= det
            print(f"{name}: rc={rc} {'DETECTED' if det else 'MISSED'} {tail}")
    print("ALL_DETECTED" if ok else "BATTERY_FAILED"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
