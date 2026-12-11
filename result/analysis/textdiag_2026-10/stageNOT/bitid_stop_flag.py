"""(2026-12-03, NOT package) Bit-identity evidence for the one edit of gdna_native_off_dev (default-off --stop_before_test).

Synthetic fixture only (random f16 features, a synthetic Flickr25k-shaped dataset root with its OWN train/test/database lists; no real
data, no real list). CPU only (CUDA_VISIBLE_DEVICES=''). The trainers run as `python SCRIPT ARGS` like the lane runs them.
Per method (bee2018, bee2021 with the real converted PRIMO predictor, read-only):
  refit mode (val_split_ratio 0, the driver's refit flags incl. --save_train_extract --save_soft_probs), every run in the SAME --out path
  (moved aside afterwards, so the stored config 'out' is equal):
    A  gdna_native_dev trainer (unmodified, ebd4dd98)          B  the same again (determinism control: A == B is required first)
    C  gdna_native_off_dev trainer, flag OFF                   D  off_dev trainer + --stop_before_test, with the fixture's test.txt and
                                                                  database.txt REMOVED (any construction of them would raise)
  stage-1 mode (val split .2, eval every 2 epochs): A1 dev, C1 off_dev flag off.
Checks: C == A byte for byte on every output file (log.csv compared without its wall-clock 'seconds' column), stdout identical;
C1 == A1 the same way; D: rc 0, no evaluation_native_dna.json / extract_*.npz, config.json == A's + {"stop_before_test": true},
checkpoint tensors (model + optimizer state) == A's, checkpoint epoch / config equal apart from the added key, log.csv equal without
'seconds', stdout = A's stdout up to the training end + the stop line.
Writes OUT_JSON (exclusive).      python -I bitid_stop_flag.py WORKDIR OUT_JSON [OFF_TREE (negative control: a mutated scratch copy)]
"""
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
DEV, OFF = "/home/yschoi/gdna_native_dev", (sys.argv[3] if len(sys.argv) > 3 else "/home/yschoi/gdna_native_off_dev")   # argv[3]: negative-control tree only
PRED = DEV + "/artifacts/primo_yield_predictor.npz"
TRAINER = "scripts/train_native_dna_baseline.py"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def make_fixture(root):
    rng = np.random.default_rng(20261203)
    ds = os.path.join(root, "dsroot", "Flickr25k", "setting1"); os.makedirs(ds)
    cache = os.path.join(root, "cache"); os.makedirs(cache)
    n = {"train": 240, "test": 30, "database": 120}
    ids = []
    for split, k in n.items():
        with open(os.path.join(ds, f"{split}.txt"), "w") as f:
            for i in range(k):
                rel = f"images/{split}_{i:04d}.jpg"; ids.append(rel)
                lab = rng.integers(0, 2, 24); lab[rng.integers(0, 24)] = 1
                f.write(rel + " " + " ".join(str(int(x)) for x in lab) + "\n")
    json.dump(ids, open(os.path.join(cache, "image_ids.json"), "w"))
    np.save(os.path.join(cache, "visual_global.f16.npy"), rng.standard_normal((len(ids), 512)).astype(np.float16))
    json.dump({"N": len(ids), "D_proj": 512, "dtype": "float16", "fixture": "synthetic"}, open(os.path.join(cache, "meta.json"), "w"))
    return os.path.join(root, "dsroot"), cache


def argv(method, dsroot, cache, out, mode):
    a = ["--method", method, "--dataset", "Flickr25k", "--setting", "setting1", "--dataset_root", dsroot, "--cache_dir", cache,
         "--out", out, "--length", "15", "--val_split_seed", "42", "--selection_metric", "neural_raw", "--gc_min", "0.4",
         "--gc_max", "0.6", "--max_run", "3", "--device", "cuda:0", "--seed", "43", "--num_workers", "0", "--extract_batch_size", "64",
         "--query_chunk", "16", "--grad_clip", "0.0", "--steps_per_epoch", "6", "--batch_size", "32", "--threshold_pairs", "3000"]
    if method == "bee2021":
        a += ["--primo_predictor_npz", PRED]
    if mode == "refit":
        a += ["--epochs", "3", "--eval_period", "3", "--val_split_ratio", "0.0", "--save_train_extract", "--save_soft_probs"]
    else:
        a += ["--epochs", "4", "--eval_period", "2", "--val_split_ratio", "0.2"]
    return a


def run(tree, args, out, keep):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GDNA_NATIVE_DNA_BASES="15")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, TRAINER] + args, cwd=tree, env=env, capture_output=True, text=True, timeout=1800)
    if os.path.exists(out):
        os.rename(out, keep)
    return p


def log_rows(path):
    rows = list(csv.DictReader(open(path)))
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows], [k for k in (rows[0].keys() if rows else [])]


def compare_dirs(a, b):
    fa, fb = sorted(os.listdir(a)), sorted(os.listdir(b))
    res = {"files_a": fa, "same_file_set": fa == fb, "byte_identical": [], "differ": []}
    for f in fa:
        if f not in fb:
            continue
        if f == "log.csv":
            ra, ca = log_rows(os.path.join(a, f)); rb, cb = log_rows(os.path.join(b, f))
            (res["byte_identical"] if (ra == rb and ca == cb) else res["differ"]).append(f + " (without seconds)")
        elif sha(os.path.join(a, f)) == sha(os.path.join(b, f)):
            res["byte_identical"].append(f)
        else:
            res["differ"].append(f)
    res["ok"] = res["same_file_set"] and not res["differ"]
    return res


def ckpt_compare(pa, pd):
    import torch
    a = torch.load(pa, map_location="cpu", weights_only=False); d = torch.load(pd, map_location="cpu", weights_only=False)
    def teq(x, y):
        if isinstance(x, torch.Tensor):
            return isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and bool(torch.equal(x, y))
        if isinstance(x, dict):
            return isinstance(y, dict) and set(x) == set(y) and all(teq(x[k], y[k]) for k in x)
        if isinstance(x, (list, tuple)):
            return isinstance(y, (list, tuple)) and len(x) == len(y) and all(teq(u, v) for u, v in zip(x, y))
        return x == y
    cfg_d = dict(d["config"]); added = cfg_d.pop("stop_before_test", None)
    return {"model_state_equal": teq(a["model"], d["model"]), "optimizer_state_equal": teq(a["optimizer"], d["optimizer"]),
            "epoch_equal": a["epoch"] == d["epoch"], "config_equal_apart_from_flag": cfg_d == a["config"], "flag_in_config": added}


def main():
    work, out_json = sys.argv[1], sys.argv[2]
    if os.path.exists(out_json) or os.path.exists(work):
        sys.exit("work dir / output exists")
    os.makedirs(work)
    t0 = time.time()
    dsroot, cache = make_fixture(work)
    rec = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)),
           "trainer_dev_sha256": sha(os.path.join(DEV, TRAINER)), "trainer_off_sha256": sha(os.path.join(OFF, TRAINER)),
           "fixture": "synthetic (random f16 features, own train/test/database lists); CPU; seed 43", "methods": {}}
    ok_all = True
    for method in ("bee2018", "bee2021"):
        m = {}
        X = os.path.join(work, f"run_{method}")
        keep = {k: os.path.join(work, f"{method}_{k}") for k in ("A", "B", "C", "D", "A1", "C1")}
        pA = run(DEV, argv(method, dsroot, cache, X, "refit"), X, keep["A"])
        pB = run(DEV, argv(method, dsroot, cache, X, "refit"), X, keep["B"])
        pC = run(OFF, argv(method, dsroot, cache, X, "refit"), X, keep["C"])
        lists = os.path.join(dsroot, "Flickr25k", "setting1")
        hidden = os.path.join(work, f"hidden_lists_{method}"); os.makedirs(hidden)
        for f in ("test.txt", "database.txt"):
            os.rename(os.path.join(lists, f), os.path.join(hidden, f))
        pD = run(OFF, argv(method, dsroot, cache, X, "refit") + ["--stop_before_test"], X, keep["D"])
        for f in ("test.txt", "database.txt"):
            os.rename(os.path.join(hidden, f), os.path.join(lists, f))
        pA1 = run(DEV, argv(method, dsroot, cache, X, "stage1"), X, keep["A1"])
        pC1 = run(OFF, argv(method, dsroot, cache, X, "stage1"), X, keep["C1"])
        m["rc"] = {"A": pA.returncode, "B": pB.returncode, "C": pC.returncode, "D": pD.returncode, "A1": pA1.returncode, "C1": pC1.returncode}
        if any(m["rc"].values()):
            m["stderr_tails"] = {k: p.stderr[-1500:] for k, p in zip("ABCD", (pA, pB, pC, pD))}
        m["determinism_A_vs_B"] = compare_dirs(keep["A"], keep["B"]); m["determinism_A_vs_B"]["stdout_equal"] = pA.stdout == pB.stdout
        m["flag_off_A_vs_C"] = compare_dirs(keep["A"], keep["C"]); m["flag_off_A_vs_C"]["stdout_equal"] = pA.stdout == pC.stdout
        m["stage1_flag_off_A1_vs_C1"] = compare_dirs(keep["A1"], keep["C1"]); m["stage1_flag_off_A1_vs_C1"]["stdout_equal"] = pA1.stdout == pC1.stdout
        dfiles = sorted(os.listdir(keep["D"])) if os.path.isdir(keep["D"]) else []
        ca = json.load(open(os.path.join(keep["A"], "config.json"))); cd = json.load(open(os.path.join(keep["D"], "config.json")))
        ckpts_a = sorted(f for f in os.listdir(keep["A"]) if f.endswith(".pth")); ckpts_d = [f for f in dfiles if f.endswith(".pth")]
        stop_line = "[native-dna] stop_before_test: final checkpoint saved; official test/database not constructed\n"
        a_train_part = pA.stdout.split("{\n", 1)[0]          # A prints json.dumps(metrics) after training; D stops before it
        la, _ = log_rows(os.path.join(keep["A"], "log.csv")); ld, _ = log_rows(os.path.join(keep["D"], "log.csv"))
        m["flag_on_D"] = {"files": dfiles, "no_test_outputs": not any(f.startswith("extract_") or f == "evaluation_native_dna.json" for f in dfiles),
                          "lists_absent_during_run": True, "config_equals_A_plus_flag": dict(ca, stop_before_test=True) == cd,
                          "same_checkpoint_names": ckpts_a == ckpts_d,
                          "checkpoint": ckpt_compare(os.path.join(keep["A"], ckpts_a[-1]), os.path.join(keep["D"], ckpts_d[-1])) if ckpts_d else None,
                          "log_equal_without_seconds": la == ld, "stdout_is_A_training_part_plus_stop_line": pD.stdout == a_train_part + stop_line}
        D = m["flag_on_D"]
        D["ok"] = bool(m["rc"]["D"] == 0 and D["no_test_outputs"] and D["config_equals_A_plus_flag"] and D["same_checkpoint_names"]
                       and D["checkpoint"] and all(D["checkpoint"][k] for k in ("model_state_equal", "optimizer_state_equal", "epoch_equal",
                                                                                 "config_equal_apart_from_flag")) and D["checkpoint"]["flag_in_config"] is True
                       and D["log_equal_without_seconds"] and D["stdout_is_A_training_part_plus_stop_line"])
        m["ok"] = bool(not any(m["rc"].values()) and m["determinism_A_vs_B"]["ok"] and m["determinism_A_vs_B"]["stdout_equal"]
                       and m["flag_off_A_vs_C"]["ok"] and m["flag_off_A_vs_C"]["stdout_equal"]
                       and m["stage1_flag_off_A1_vs_C1"]["ok"] and m["stage1_flag_off_A1_vs_C1"]["stdout_equal"] and D["ok"])
        ok_all &= m["ok"]; rec["methods"][method] = m
    rec["seconds"] = round(time.time() - t0, 1); rec["pass"] = bool(ok_all)
    with open(out_json, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: {"ok": v["ok"], "rc": v["rc"], "A_vs_C_identical": v["flag_off_A_vs_C"]["byte_identical"],
                          "D": {x: v["flag_on_D"][x] for x in ("files", "ok")}} for k, v in rec["methods"].items()}, indent=1))
    print("PASS" if ok_all else "FAIL", rec["seconds"], "s")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
