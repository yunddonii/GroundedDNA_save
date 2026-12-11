"""(2026-12-03, NOT package) May the six seed-42 stage-1 cells of today's validation-only native run be reused as the seed-42 stage 1 of
the official 3-seed table? Reuse only if each matches what a fresh stage-1 run would use. CPU only, reads no official list.

  not_reuse_check.py build --out S42_REUSE.json
    per cell (bee2018 / bee2021 x MSCOCO / NUSWIDE / Flickr25k, seed 42), all must hold:
     R1 stored selection audit: sealed kind (estar_sealed_verify_selection, is_estar, no smoke horizon), seed 42, method / dataset /
        stage-1 dir / cache / dataset root as the lane uses them, tool and driver sha = the frozen gdna_native_dev files;
     R2 the sealed driver's _verify_selection, run NOW on the stage-1 dir, returns exactly the stored audit (config, split, the full
        5-epoch grid, earliest-maximum E*, every eval JSON / checkpoint sha);
     R3 config: the dry-run stage-1 argv for seed 42 (not_argv.stage1_argv, = the driver's stage1_command; ARGV_DRYRUN_DIFF) parsed by
        the frozen trainer's OWN parser and _resolve_args (main() stopped at _resolve_args; device kept) equals config.json on every
        key except the three run outputs feature_distance_threshold_resolved / input_dim / parameter_count;
     R4 split: a fresh carve (CachedFeatureDataset train labels, carve_val_indices(.1, 42), as the trainer does) equals val_split.json;
     R5 source: gdna_native_dev EXEC_MANIFEST sha = ebe7e12a and verifies now; the lane status shows exec_manifest_start/end OK with
        that sha, '<cell> imports=OK' and '<cell> rc=0'; the cell's train / audit import records: script = the frozen trainer / audit,
        exit 0, every loaded file under gdna_native_dev listed with its current sha, nothing from GroundedDNA / gdna_ndb_dev; the
        recorded trainer argv equals the dry-run stage-1 argv token for token;
     R6 inputs: the cache meta.json / image_ids.json / visual_global.f16.npy sha now, each older than the cell's config.json (unchanged
        since the run); the PRIMO predictor sha a17d51f2 (bee2021).
  not_reuse_check.py verify --record S42_REUSE.json --cell M:DS --out OUT.json
    lane time: the stored audit still hashes to the record and _verify_selection run now equals the recorded audit; writes an
    audit-shaped record (selection_kind estar_sealed_verify_selection_reused, is_estar true, "audit" = the verified result).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

NOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, NOT)
import not_argv  # noqa: E402

DEV = "/home/yschoi/gdna_native_dev"
DEV_MANIFEST_SHA = "ebe7e12ada3b1e09d678a6a766aba566cd2407e2df605408cd5543d7867cb8a5"
PRED_SHA = "a17d51f2d288472f5a4ddc7aefd81c4d4737f8ae2dd67ceb8bc064092a98133f"
R = "/home/yschoi/gdna_native_runs"
LANES = {("bee2018", "MSCOCO"): R + "/recovery/bee2018_mscoco_once_20261203", ("bee2018", "NUSWIDE"): R + "/full/lane5",
         ("bee2018", "Flickr25k"): R + "/full/lane5", ("bee2021", "MSCOCO"): R + "/full/lane3",
         ("bee2021", "NUSWIDE"): R + "/full/lane3", ("bee2021", "Flickr25k"): R + "/full/lane4"}
RESOLVED_OUTPUTS = ("feature_distance_threshold_resolved", "input_dim", "parameter_count")
FOREIGN = ("/home/yschoi/GroundedDNA/", "/home/yschoi/gdna_ndb_dev/")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(tree_file, name):
    spec = importlib.util.spec_from_file_location(name, tree_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def paths(method, dataset):
    lane = LANES[(method, dataset)]; tag = f"{method}_{dataset.lower()}"
    return {"lane": lane, "tag": tag, "stage1": os.path.join(lane, "cells", f"{tag}_15nt_s42", "stage1"),
            "audit": os.path.join(lane, "codes", f"{tag}_s42_selection_audit.json"),
            "status": os.path.join(lane, "logs", "lane.status"),
            "rec_train": os.path.join(lane, "logs", f"{tag}.imports.train.json"),
            "rec_audit": os.path.join(lane, "logs", f"{tag}.imports.audit.json")}


def jnorm(x):
    return json.loads(json.dumps(x))


def fresh_selection(method, dataset, stage1):
    drv = not_argv.load_driver(DEV, "not_reuse_driver_dev")
    return jnorm(drv._verify_selection(Path(stage1), method=method, dataset=dataset, setting="setting1", seed=42,
                                       cache_dir=Path(not_argv.CACHE[dataset]).resolve(), dataset_root=Path(not_argv.DS_ROOT).resolve(),
                                       predictor=Path(not_argv.PRED).resolve() if method == "bee2021" else None, protocol=15))


def parsed_config(argv):
    """The frozen trainer's own parser + _resolve_args on ARGV (main() stopped right after parse_args; CUDA fallback not applied)."""
    tr = load(os.path.join(DEV, "scripts", "train_native_dna_baseline.py"), "not_reuse_trainer_dev")
    box = {}

    class _Stop(Exception):
        pass

    orig = tr._resolve_args

    def capture(args):
        box["args"] = args
        raise _Stop()

    tr._resolve_args = capture
    saved = sys.argv
    sys.argv = [str(argv[1])] + [str(x) for x in argv[2:]]
    try:
        tr.main()
    except _Stop:
        pass
    finally:
        sys.argv = saved
        tr._resolve_args = orig
    args = box["args"]
    dev = args.device
    args.device = "cpu"               # _resolve_args only rewrites a cuda device when CUDA is unavailable (this CPU process)
    orig(args)
    args.device = dev
    return jnorm(vars(args))


def check_cell(method, dataset, man_files):
    P = paths(method, dataset); res = {"cell": f"{method}:{dataset}:42", **P}
    audit = json.load(open(P["audit"])); res["audit_sha256"] = sha(P["audit"])
    pred = audit.get("primo_predictor_npz")
    r1 = (audit.get("selection_kind") == "estar_sealed_verify_selection" and audit.get("is_estar") is True
          and audit.get("smoke_horizon") is None and audit.get("seed") == 42 and audit.get("method") == method
          and audit.get("dataset") == dataset and audit.get("stage1_dir") == os.path.realpath(P["stage1"])
          and audit.get("cache_dir") == os.path.realpath(not_argv.CACHE[dataset])
          and audit.get("dataset_root") == os.path.realpath(not_argv.DS_ROOT)
          and audit.get("tool_sha256") == man_files.get(DEV + "/native/native_select_audit.py")
          and audit.get("driver_sha256") == man_files.get(DEV + "/scripts/run_native_dna_p0.py")
          and ((pred is None) if method == "bee2018" else (pred and pred.get("sha256") == PRED_SHA)))
    res["R1_stored_audit"] = bool(r1)
    fresh = fresh_selection(method, dataset, P["stage1"])
    res["R2_verify_selection_now_equals_stored"] = fresh == audit["audit"]
    argv = [str(x) for x in not_argv.stage1_argv(method, dataset, 42, P["stage1"])]
    cfg = json.load(open(os.path.join(P["stage1"], "config.json"))); exp = parsed_config(argv)
    keys = (set(cfg) | set(exp)) - set(RESOLVED_OUTPUTS)
    res["R3_config_key_differences"] = sorted(k for k in keys if cfg.get(k, "<absent>") != exp.get(k, "<absent>"))
    res["R3_config"] = not res["R3_config_key_differences"]
    res["resolved_outputs"] = {k: cfg.get(k) for k in RESOLVED_OUTPUTS}
    import numpy as np
    import baseline.base_model as bm        # the trainer's own instances (DEV is first on sys.path after the driver / trainer load)
    import val_split as vs
    if not (bm.__file__.startswith(DEV + "/") and vs.__file__.startswith(DEV + "/")):
        raise SystemExit(f"split modules not from {DEV}: {bm.__file__} {vs.__file__}")
    full = bm.CachedFeatureDataset(dataset, "setting1", "train", not_argv.DS_ROOT, not_argv.CACHE[dataset])
    opt, val, strategy = vs.carve_val_indices(np.asarray(full.labels), 0.1, 42)
    split = json.load(open(os.path.join(P["stage1"], "val_split.json")))
    res["R4_split"] = bool([int(x) for x in val] == split["val_indices"] and len(opt) == split["n_opt"] and len(full) == split["n_full"]
                          and strategy == split["strategy"] and split["ratio"] == 0.1 and split["seed"] == 42)
    status = open(P["status"]).read().splitlines()
    cell = f"{method}:{dataset}"
    st_ok = (any(f"exec_manifest_start=OK manifest_sha256={DEV_MANIFEST_SHA}" in l for l in status)
             and any(f"exec_manifest_end=OK manifest_sha256={DEV_MANIFEST_SHA}" in l for l in status)
             and any(f" {cell} imports=OK" in l for l in status) and any(l.endswith(f" {cell} rc=0") for l in status))
    rec_ok, rec_notes = True, []
    for key, script in (("rec_train", DEV + "/scripts/train_native_dna_baseline.py"), ("rec_audit", DEV + "/native/native_select_audit.py")):
        rec = json.load(open(P[key]))
        if rec["script"] != script or rec.get("exit") not in (0, "0"):
            rec_ok = False; rec_notes.append(f"{key}: script/exit")
        for f in rec["files"] + [rec["script"]]:
            if f.startswith(FOREIGN):
                rec_ok = False; rec_notes.append(f"foreign {f}")
            elif f.startswith(DEV + "/") and (f not in man_files or sha(f) != man_files[f]):
                rec_ok = False; rec_notes.append(f"unlisted/changed {f}")
    tr_rec = json.load(open(P["rec_train"]))
    res["recorded_trainer_argv_equals_dry_run"] = [str(x) for x in tr_rec["argv"][1:]] == argv[2:]
    res["R5_source"] = bool(st_ok and rec_ok and res["recorded_trainer_argv_equals_dry_run"])
    res["R5_notes"] = rec_notes
    cmt = os.path.getmtime(os.path.join(P["stage1"], "config.json")); inputs = {}
    for f in ("meta.json", "image_ids.json", "visual_global.f16.npy"):
        p = os.path.join(not_argv.CACHE[dataset], f)
        inputs[p] = {"sha256": sha(p), "older_than_stage1_config": os.path.getmtime(p) < cmt}
    if method == "bee2021":
        inputs[not_argv.PRED] = {"sha256": sha(not_argv.PRED), "older_than_stage1_config": os.path.getmtime(not_argv.PRED) < cmt}
    res["inputs"] = inputs
    res["R6_inputs"] = all(v["older_than_stage1_config"] for v in inputs.values()) and (method == "bee2018" or inputs[not_argv.PRED]["sha256"] == PRED_SHA)
    res["best_epoch_zero_based"] = audit["audit"]["best_epoch_zero_based"]
    res["best_val_raw_mAP_at_R"] = audit["audit"]["best_val_raw_mAP_at_R"]
    res["verified_audit"] = audit["audit"]
    res["reuse"] = all(res[k] for k in ("R1_stored_audit", "R2_verify_selection_now_equals_stored", "R3_config", "R4_split", "R5_source", "R6_inputs"))
    return res


def build(out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    if sha(DEV + "/native/EXEC_MANIFEST.json") != DEV_MANIFEST_SHA:
        raise SystemExit("gdna_native_dev EXEC_MANIFEST changed")
    man = json.load(open(DEV + "/native/EXEC_MANIFEST.json")); man_files = {e["path"]: e["sha256"] for e in man["files"]}
    bad = [p for p, h in man_files.items() if sha(p) != h]
    if bad:
        raise SystemExit(f"gdna_native_dev files changed: {bad}")
    rec = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)),
           "dev_exec_manifest_sha256": DEV_MANIFEST_SHA, "dev_exec_manifest_files_verified": len(man_files),
           "note_bee2018_mscoco": ("the seed-42 bee2018 MSCOCO stage 1 is the Amendment-2 recovery (from scratch, same argv, timeout 70m) "
                                   "of the lane5 attempt that ended rc 124; the timed-out attempt is never used"),
           "cells": []}
    for method in not_argv.METHODS:
        for dataset in not_argv.CACHE:
            rec["cells"].append(check_cell(method, dataset, man_files))
    rec["decision"] = "REUSE all six" if all(c["reuse"] for c in rec["cells"]) else "DO NOT REUSE: " + ", ".join(c["cell"] for c in rec["cells"] if not c["reuse"])
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"decision": rec["decision"], "cells": [{k: c[k] for k in ("cell", "R1_stored_audit", "R2_verify_selection_now_equals_stored",
                      "R3_config", "R3_config_key_differences", "R4_split", "R5_source", "R6_inputs", "best_epoch_zero_based", "reuse")}
                      for c in rec["cells"]]}, indent=1))
    return 0 if rec["decision"].startswith("REUSE") else 1


def verify(record, cell, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    rec = json.load(open(record))
    if not rec["decision"].startswith("REUSE"):
        raise SystemExit("record does not allow reuse")
    method, dataset = cell.split(":")
    c = [x for x in rec["cells"] if x["cell"] == f"{method}:{dataset}:42"]
    if len(c) != 1 or not c[0]["reuse"]:
        raise SystemExit(f"{cell}: not a reusable seed-42 cell")
    c = c[0]
    if sha(c["audit"]) != c["audit_sha256"]:
        raise SystemExit(f"{cell}: stored audit changed since the reuse record")
    fresh = fresh_selection(method, dataset, c["stage1"])
    if fresh != c["verified_audit"]:
        raise SystemExit(f"{cell}: _verify_selection now differs from the reuse record")
    stored = json.load(open(c["audit"]))
    outrec = {"tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "created": time.strftime("%F %T %Z"),
              "selection_kind": "estar_sealed_verify_selection_reused", "is_estar": True, "smoke_horizon": None,
              "method": method, "dataset": dataset, "seed": 42, "stage1_dir": stored["stage1_dir"], "cache_dir": stored["cache_dir"],
              "dataset_root": stored["dataset_root"], "primo_predictor_npz": stored["primo_predictor_npz"],
              "reuse_record": {"path": os.path.realpath(record), "sha256": sha(record)},
              "stored_audit": {"path": c["audit"], "sha256": c["audit_sha256"]}, "audit": fresh, "estar_eval": stored["estar_eval"]}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "x") as f:
        json.dump(outrec, f, indent=1)
    print(json.dumps({"cell": cell, "best_epoch_zero_based": fresh["best_epoch_zero_based"],
                      "selected": fresh["selected_stage1_checkpoint"]["sha256"]}))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "verify"))
    ap.add_argument("--out", required=True); ap.add_argument("--record"); ap.add_argument("--cell")
    a = ap.parse_args()
    os.environ.setdefault("GDNA_NATIVE_DNA_BASES", "15")
    return build(a.out) if a.mode == "build" else verify(a.record, a.cell, a.out)


if __name__ == "__main__":
    sys.exit(main())
