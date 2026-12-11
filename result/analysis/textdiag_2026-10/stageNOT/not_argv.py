"""(2026-12-03, NOT package) Trainer argv for the NOT lane, built by the sealed driver's OWN _training_command (run_native_dna_p0.py,
loaded unmodified under a private module name), with the values the driver's main() passes (dataset root, cache, device cuda:0,
num_workers 4, extract batch 512, query chunk 64, setting1, the PRIMO predictor for bee2021 only).

  not_argv.py stage1 --method M --dataset DS --seed S --out DIR [--epochs N]
      gdna_native_dev driver (REPO = gdna_native_dev: the unmodified trainer ebd4dd98 that ran seed 42). = the driver's stage1_command:
      epochs = the source horizon (65 / 100) or N for a labelled smoke, eval_period 5, val_split_ratio 0.1, no extract flags.
  not_argv.py refit --method M --dataset DS --seed S --estar E --out DIR
      gdna_native_off_dev driver (REPO = gdna_native_off_dev: the trainer with the default-off flag). = the driver's refit_command
      (run_native_dna_p0.py main(): epochs = eval_period = E+1, val_split_ratio 0.0, --save_train_extract --save_soft_probs) followed by
      the one extra token --stop_before_test.
  Both print the argv NUL-separated on stdout (argv[0] = the interpreter, argv[1] = the trainer script), for `mapfile -d ''`.
  not_argv.py dryrun-diff --out JSON
      for every seed-43/44 cell (bee2018, bee2021 x MSCOCO, NUSWIDE, Flickr25k) and the six seed-42 cells: runs the REAL driver
      `run_native_dna_p0.py --dry-run` (gdna_native_dev) inside bubblewrap with the six setting1 test.txt / database.txt files masked
      by an empty read-only file and /data by an empty tmpfs (the dry run hashes the split lists for its protocol identity; masking
      keeps the official list bytes unread; the printed stage-1 argv does not depend on them), /tmp a private tmpfs (the driver's hash
      memo). Compares its stage1_command with `stage1` above token by token: only the value after --out may differ. Also records
      the refit argv for E* = horizon-1 next to the driver's _training_command refit call with --stop_before_test removed. Exclusive.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
DEV, OFF = "/home/yschoi/gdna_native_dev", "/home/yschoi/gdna_native_off_dev"
DS_ROOT = "/home/yschoi/GroundedDNA/dataset"
PRED = "/home/yschoi/gdna_native_dev/artifacts/primo_yield_predictor.npz"
CACHE = {"Flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f",
         "NUSWIDE": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "MSCOCO": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"}
METHODS = ("bee2018", "bee2021")
SEEDS = (42, 43, 44)
STOP = "--stop_before_test"


def load_driver(tree, name):
    os.environ.setdefault("GDNA_NATIVE_DNA_BASES", "15")
    if os.environ["GDNA_NATIVE_DNA_BASES"] != "15":
        raise SystemExit("GDNA_NATIVE_DNA_BASES must be 15")
    spec = importlib.util.spec_from_file_location(name, os.path.join(tree, "scripts", "run_native_dna_p0.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.MATCHED_LENGTH != 15:
        raise SystemExit(f"driver MATCHED_LENGTH {mod.MATCHED_LENGTH} != 15")
    return mod


def _common(drv, method, dataset, seed):
    if method not in METHODS or dataset not in CACHE or seed not in SEEDS:
        raise SystemExit(f"bad cell {method}:{dataset}:{seed}")
    if os.path.realpath(sys.executable) != os.path.realpath(PY):
        raise SystemExit(f"interpreter {sys.executable} is not {PY}")
    return dict(method=method, dataset=dataset, setting="setting1", dataset_root=drv._absolute(DS_ROOT),
                cache_dir=drv._absolute(CACHE[dataset]), seed=seed, device="cuda:0", num_workers=4, extract_batch_size=512,
                query_chunk=64, predictor=drv._absolute(PRED) if method == "bee2021" else None)


def stage1_argv(method, dataset, seed, out, epochs=None):
    drv = load_driver(DEV, "not_argv_driver_dev")
    horizon = int(drv.SOURCE_PROFILES[method]["horizon"])
    if epochs is not None and not (0 < epochs < horizon and epochs % drv.EVAL_PERIOD == 0):
        raise SystemExit(f"smoke epochs {epochs} must be a positive multiple of 5 below {horizon}")
    return drv._training_command(**_common(drv, method, dataset, seed), output=Path(out), epochs=epochs or horizon,
                                 eval_period=drv.EVAL_PERIOD, val_ratio=drv.VAL_RATIO, save_train_extract=False, save_soft_probs=False)


def refit_argv(method, dataset, seed, estar, out):
    drv = load_driver(OFF, "not_argv_driver_off")
    horizon = int(drv.SOURCE_PROFILES[method]["horizon"])
    if not (0 <= estar < horizon):
        raise SystemExit(f"E* {estar} outside 0..{horizon - 1}")
    cmd = drv._training_command(**_common(drv, method, dataset, seed), output=Path(out), epochs=estar + 1, eval_period=estar + 1,
                                val_ratio=0.0, save_train_extract=True, save_soft_probs=True)
    return cmd + [STOP]


def emit(cmd):
    sys.stdout.write("\0".join(str(x) for x in cmd) + "\0")
    sys.stdout.flush()


def bwrap_dry_run(method, dataset, seed, result_root, empty):
    masks = []
    for ds in CACHE:
        for f in ("test.txt", "database.txt"):
            masks += ["--ro-bind", empty, os.path.join(DS_ROOT, ds, "setting1", f)]
    cmd = ["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/data", "--tmpfs", "/tmp", *masks, "--chdir", "/",
           "--setenv", "GDNA_NATIVE_DNA_BASES", "15", "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--unsetenv", "PYTHONPATH",
           "--setenv", "CUDA_VISIBLE_DEVICES", "",
           PY, "-B", os.path.join(DEV, "scripts", "run_native_dna_p0.py"), "--method", method, "--dataset", dataset,
           "--cache-dir", CACHE[dataset], "--dataset-root", DS_ROOT, "--result-root", result_root, "--seed", str(seed), "--dry-run"]
    if method == "bee2021":
        cmd += ["--allow-main-ineligible-diagnostic", "--primo-predictor-npz", PRED]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        raise SystemExit(f"dry run failed {method}:{dataset}:{seed}: {p.stderr[-2000:]}")
    return json.loads(p.stdout[p.stdout.index("{"):]), cmd


def diff_tokens(a, b, allowed=("--out",)):
    if len(a) != len(b):
        return [f"length {len(a)} != {len(b)}"]
    bad = []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y and not (i > 0 and a[i - 1] in allowed and b[i - 1] in allowed):
            bad.append(f"token {i}: {x!r} != {y!r}")
    return bad


def dryrun_diff(out_json):
    if os.path.exists(out_json):
        raise SystemExit(f"{out_json} exists")
    rec = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "rule": "only the value after --out may differ",
           "masking": "bubblewrap: six setting1 test.txt / database.txt masked by an empty read-only file, /data and /tmp private tmpfs",
           "cells": []}
    ok = True
    with tempfile.TemporaryDirectory() as td:
        empty = os.path.join(td, "EMPTY"); open(empty, "w").close()
        for seed in SEEDS:
            for method in METHODS:
                for dataset in CACHE:
                    dry, bw = bwrap_dry_run(method, dataset, seed, "/tmp/not_dryrun_result_root", empty)
                    out = f"/home/yschoi/gdna_native_runs/NOT_LANE_ROOT/cells/{method}_{dataset.lower()}_s{seed}/stage1"
                    mine = stage1_argv(method, dataset, seed, out)
                    d = diff_tokens([str(x) for x in dry["stage1_command"]], [str(x) for x in mine])
                    drv = load_driver(OFF, "not_argv_driver_off")
                    h = int(drv.SOURCE_PROFILES[method]["horizon"])
                    r_out = out.replace("/stage1", "/refit")
                    refit = refit_argv(method, dataset, seed, h - 1, r_out)
                    ref = drv._training_command(**_common(drv, method, dataset, seed), output=Path(r_out), epochs=h, eval_period=h,
                                                val_ratio=0.0, save_train_extract=True, save_soft_probs=True)
                    rd = diff_tokens([str(x) for x in ref], [str(x) for x in refit[:-1]], allowed=())
                    c = {"cell": f"{method}:{dataset}:{seed}", "dry_run_blockers": dry["blockers"],
                         "dry_run_stage1_command": [str(x) for x in dry["stage1_command"]], "lane_stage1_argv": [str(x) for x in mine],
                         "stage1_diff_outside_out": d, "refit_argv_example_estar_horizon_minus_1": [str(x) for x in refit],
                         "refit_extra_tokens": [str(x) for x in refit[len(ref):]], "refit_diff_vs_driver_call": rd,
                         "ok": not d and not rd and refit[-1] == STOP and len(refit) == len(ref) + 1}
                    ok &= c["ok"]; rec["cells"].append(c)
    rec["pass"] = bool(ok)
    with open(out_json, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"pass": ok, "cells": [(c["cell"], c["ok"], c["stage1_diff_outside_out"]) for c in rec["cells"]]}, indent=0))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("stage1", "refit", "dryrun-diff"))
    ap.add_argument("--method"); ap.add_argument("--dataset"); ap.add_argument("--seed", type=int)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=None); ap.add_argument("--estar", type=int)
    a = ap.parse_args()
    if a.mode == "dryrun-diff":
        return dryrun_diff(a.out)
    if a.mode == "stage1":
        emit(stage1_argv(a.method, a.dataset, a.seed, a.out, a.epochs))
    else:
        if a.estar is None:
            raise SystemExit("--estar is required for refit")
        emit(refit_argv(a.method, a.dataset, a.seed, a.estar, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
