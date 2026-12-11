#!/usr/bin/env python
"""Timing / read-set smoke for SR scoring with RANDOM codes (no model result is scored).

Takes the population (paths, rows, labels) of one real attempt-2 npz, replaces every code
array with seeded random bases, and runs the unchanged sr_score.py main path once with
N_MODELS random models and --baseline (the largest planned invocation shape). Records
wall time and every file the scorer opens (sys.addaudithook 'open'). Random npz and the
random-score json go to --work (scratch); only timing + read set go to --summary.
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.join(HERE, "out", "codes_attempt2_20261125")
N_MODELS = 7


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("coco", "nus", "flickr"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    src = np.load(os.path.join(CODES, f"CURRENT_{a.dataset}_s42.npz"))
    keep = {k: src[k] for k in ("q_rows", "g_rows", "q_paths", "g_paths", "q_labels", "g_labels")}
    paths = []
    for i in range(N_MODELS):
        rng = np.random.default_rng(1000 + i)
        z = dict(keep)
        for k in ("q_dna", "g_dna", "q_slot", "g_slot"):
            z[k] = rng.integers(0, 4, size=src[k].shape, dtype=np.int8)
        p = os.path.join(a.work, f"RANDOM{i}_{a.dataset}.npz")
        np.savez(p, **z)
        paths.append(p)
    out = os.path.join(a.work, f"random_{a.dataset}.json")
    argv = ["sr_score.py", "--dataset", a.dataset, "--out", out, "--baseline", "RANDOM0"]
    for i, p in enumerate(paths):
        argv += ["--codes", f"RANDOM{i}={p}"]
    opened = set()

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], str):
            opened.add(os.path.abspath(args[0]))
    sys.addaudithook(hook)
    sys.argv = argv
    t0 = time.time()
    runpy.run_path(os.path.join(HERE, "sr_score.py"), run_name="__main__")
    dt = time.time() - t0
    work = os.path.abspath(a.work)
    reads = sorted(p for p in opened if not p.startswith(work) and os.path.isfile(p)
                   and "/site-packages/" not in p and "/lib/python" not in p
                   and not p.endswith((".pyc",)))
    summary = {"dataset": a.dataset, "n_models": N_MODELS, "wall_s": round(dt, 2),
               "n_query": int(len(keep["q_rows"])), "n_gallery": int(len(keep["g_rows"])),
               "codes": "RANDOM (seeded 1000+i); population from CURRENT_s42 npz",
               "reads": {p: sha(p) for p in reads},
               "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    with open(a.summary, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "reads"}), "n_reads", len(reads))


if __name__ == "__main__":
    main()
