"""(2026-11-25, round 10) Mutation battery for table_wk3.py: each mutant is a COPY of the module in a temporary directory with one whole
condition changed; the fixture tests must fail on every mutant and pass on the unmodified copy. The real file is never edited.
Usage: mutants_table_wk3.py  -> prints one line per mutant and exits 0 only if the baseline passes and every mutant is detected."""
import os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), "table_wk3.py")
TEST = os.path.join(HERE, "test_table_wk3.py"); PY = sys.executable
MUTANTS = [
    ("prec_strict_to_ge", "def _gt(a, b):\n    return None if a is None or b is None else a > b", "def _gt(a, b):\n    return None if a is None or b is None else a >= b"),
    ("E1_ge_to_gt", "def _ge(a, b):\n    return None if a is None or b is None else a >= b", "def _ge(a, b):\n    return None if a is None or b is None else a > b"),
    ("prec_count_3_to_2", 'r["prec_up"] >= 3 and', 'r["prec_up"] >= 2 and'),
    ("E1_count_3_to_2", 'r["E1_not_down"] >= 3 and', 'r["E1_not_down"] >= 2 and'),
    ("dec_tol_sign", "md[ARM] >= md[REF] - DEC_TOL", "md[ARM] >= md[REF] + DEC_TOL"),
    ("nolabel_le_to_lt", 'd[ARM]["nolabel"] <= d[REF]["nolabel"]', 'd[ARM]["nolabel"] < d[REF]["nolabel"]'),
    ("map_tol_dropped", 'd[ARM]["mAP"] >= d[REF]["mAP"] - MAP_TOL', 'd[ARM]["mAP"] >= d[REF]["mAP"]'),
    ("na_counts_as_met", 'r["dec_ok"] is True', 'r["dec_ok"] is not False'),
    ("datasets_2_to_1", '"seed_extension_candidate": n >= 2', '"seed_extension_candidate": n >= 1'),
]


def run(path):
    env = dict(os.environ, TABLE_WK3_PATH=path, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST], env=env, capture_output=True, text=True, timeout=300)
    return p.returncode, (p.stdout.strip().splitlines() or [""])[-1]


def main():
    src = open(SRC).read(); ok = True
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "table_wk3.py"); shutil.copy(SRC, base)
        rc, tail = run(base); print(f"baseline rc={rc} {tail}"); ok &= rc == 0
        for name, a, b in MUTANTS:
            assert src.count(a) == 1, f"mutant {name}: anchor found {src.count(a)} times"
            mp = os.path.join(td, f"m_{name}.py"); open(mp, "w").write(src.replace(a, b))
            rc, tail = run(mp); det = rc != 0; ok &= det
            print(f"{name}: rc={rc} {'DETECTED' if det else 'MISSED'} {tail}")
    print("ALL_DETECTED" if ok else "BATTERY_FAILED"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
