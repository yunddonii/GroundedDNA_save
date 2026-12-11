"""MAQ output cap (PREREGISTRATION_MAQ.md section 3 'output cap 2 GiB per dataset, checked after completion'; made executable per
supervision 2026-11-28). Sums the sizes of the given files (a missing file counts as an error), writes OUT once and exits 0 when
total <= cap, 1 when total > cap or a file is missing. Never deletes anything.
Usage: maq_output_cap.py --cap BYTES --out OUT.json FILE [FILE ...]"""
import argparse
import json
import os
import sys

CAP_DEFAULT = 2 * 1024 ** 3


def total(files):
    missing = [f for f in files if not os.path.isfile(f)]
    return sum(os.path.getsize(f) for f in files if os.path.isfile(f)), missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=CAP_DEFAULT)
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    t, miss = total(a.files)
    ok = not miss and t <= a.cap
    json.dump({"files": {f: (os.path.getsize(f) if os.path.isfile(f) else None) for f in a.files}, "total_bytes": t, "cap_bytes": a.cap,
               "missing": miss, "pass": ok}, open(a.out, "w"), indent=1)
    print(f"[maq-cap] total {t} bytes, cap {a.cap}, missing {len(miss)} -> {'ok' if ok else 'OVER / MISSING'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
