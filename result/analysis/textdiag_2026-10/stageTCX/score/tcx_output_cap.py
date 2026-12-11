"""TCX scoring output caps (PREREGISTRATION_TCX.md §4: extraction 2 GiB and D-a 200 MiB, checked after completion; supervision 22:2x S2).
Sums the sizes of every regular file under the given directories and the given files (a missing directory or file is an error), writes
OUT once, exits 0 when total <= cap and nothing is missing, 1 otherwise. Never deletes anything.
Usage: tcx_output_cap.py --cap BYTES --out OUT.json [--dir D ...] [--file F ...]"""
import argparse
import json
import os
import sys


def collect(dirs, files):
    sizes, missing = {}, []
    for d in dirs:
        if not os.path.isdir(d):
            missing.append(d)
            continue
        for root, _, fs in os.walk(d):
            for f in fs:
                p = os.path.join(root, f)
                if os.path.isfile(p) and not os.path.islink(p):
                    sizes[p] = os.path.getsize(p)
    for f in files:
        if os.path.isfile(f):
            sizes[f] = os.path.getsize(f)
        else:
            missing.append(f)
    return sizes, missing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dir", action="append", default=[])
    ap.add_argument("--file", action="append", default=[])
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    if not a.dir and not a.file:
        print("nothing to measure")
        return 2
    sizes, miss = collect(a.dir, a.file)
    t = sum(sizes.values())
    ok = not miss and t <= a.cap
    json.dump({"dirs": a.dir, "files": a.file, "n_files": len(sizes), "total_bytes": t, "cap_bytes": a.cap, "missing": miss, "pass": ok},
              open(a.out, "w"), indent=1)
    print(f"[tcx-cap] {len(sizes)} files, total {t} bytes, cap {a.cap}, missing {len(miss)} -> {'ok' if ok else 'OVER / MISSING (kept)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
