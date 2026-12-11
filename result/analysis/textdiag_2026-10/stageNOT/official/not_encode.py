"""(2026-12-03, NOT official stage) Encode the official query / database rows with each bound refit checkpoint, using the FROZEN trainer's
own code path (gdna_native_off_dev/scripts/train_native_dna_baseline.py, the trainer that produced the checkpoints): _build_model
(loading=True) + strict load_state_dict, _make_dataset(args, "test" / "database") = CachedFeatureDataset over the official feature dir
(not_features.py official; cache_dir replaced, nothing else), _extract_dataset (the trainer's DataLoader + baseline.native_dna.
extract_native_codes, the trainer's extract_batch_size / num_workers / device rule), _paths. This is the extraction the refit itself would
have run after its final checkpoint had it not stopped before test (--stop_before_test). No projection, no metric here.

  not_encode.py --manifest MAN.json --man-sha SHA --dataset DS --features DIR --out_dir DIR
Per endpoint of DS (the manifest's 2 methods x 3 seeds), gates (refuse = exit 2, nothing of that dataset kept):
  E1 the checkpoint BYTES loaded hash to the manifest's checkpoint sha256 (= the endpoint record's); payload epoch = record epoch;
     payload config = the record's effective args on every key it stores.
  E2 features: CachedFeatureDataset rows of test / database = the features meta n_query / n_database; input_dim = config input_dim.
  E3 codes: integer [N, 15], values 0..3; deployment codes = neural_raw (bee2018 / bee2021 have no post-processing step);
     loader labels = list labels row by row.
Writes DIR/<run_tag>/{raw.npz (apply_gf.py input: q_bases, g_bases, q_paths, g_paths, q_labels, g_labels), extract_query.npz,
extract_db.npz (terminal_compare layout: base_indices int64, image_paths, multi_hot_labels int8), encode_report.json}, all
np.savez_compressed. DIR must not exist.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from argparse import Namespace

import numpy as np

OFF = "/home/yschoi/gdna_native_off_dev"
TRAINER = OFF + "/scripts/train_native_dna_baseline.py"
L = 15


class GateError(Exception):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_trainer():
    if OFF not in sys.path:
        sys.path.insert(0, OFF)
    spec = importlib.util.spec_from_file_location("not_encode_trainer_off", TRAINER)
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    return tr


def check_codes(name, a, n):
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.integer) or a.shape != (n, L) or (a.size and (a.min() < 0 or a.max() > 3)):
        raise GateError(f"E3 {name}: dtype {a.dtype} shape {a.shape} or values outside 0..3")
    return a.astype(np.int8)


def encode_endpoint(tr, ep, features, device, meta):
    import torch
    blob = open(ep["checkpoint"], "rb").read()
    if hashlib.sha256(blob).hexdigest() != ep["checkpoint_sha256"]:
        raise GateError(f"E1 {ep['run_tag']}: checkpoint bytes differ from the manifest sha")
    rec = json.load(open(ep["record"]))
    if sha(ep["record"]) != ep["record_sha256"] or rec["checkpoint"]["sha256"] != ep["checkpoint_sha256"]:
        raise GateError(f"E1 {ep['run_tag']}: endpoint record differs from the manifest")
    payload = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    cfg = json.loads(json.dumps(payload["config"]))
    if int(payload.get("epoch", -1)) != int(rec["epoch"]) or any(rec["effective_args"].get(k, "<absent>") != v for k, v in cfg.items()):
        raise GateError(f"E1 {ep['run_tag']}: checkpoint epoch / config differ from the endpoint record")
    if (cfg["method"], cfg["dataset"], int(cfg["seed"])) != (ep["method"], ep["dataset"], int(ep["seed"])):
        raise GateError(f"E1 {ep['run_tag']}: checkpoint method / dataset / seed differ")
    args = Namespace(**dict(cfg, cache_dir=features, device=device))
    input_dim = int(rec["effective_args"]["input_dim"])
    try:
        model = tr._build_model(Namespace(**cfg), input_dim, loading=True)
        model.load_state_dict(payload["model"], strict=True)
    except (RuntimeError, KeyError, TypeError, ValueError) as e:
        raise GateError(f"E1 {ep['run_tag']}: checkpoint does not strict-load into the frozen trainer's model: {e}")
    model.to(device).eval()
    out = {}
    for s, mode in (("q", "test"), ("g", "database")):
        d = tr._make_dataset(args, mode)
        if int(d.visual_global.shape[1]) != input_dim:
            raise GateError(f"E2 feature dim {d.visual_global.shape[1]} != input_dim {input_dim}")
        want = meta["n_query"] if s == "q" else meta["n_database"]
        if len(d) != want:
            raise GateError(f"E2 {mode}: {len(d)} rows != features meta {want}")
        raw, deploy, labels, _ = tr._extract_dataset(model, d, args)
        raw, deploy = check_codes(f"{s} neural_raw", raw, len(d)), check_codes(f"{s} deployment", deploy, len(d))
        if not np.array_equal(raw, deploy):
            raise GateError("E3 deployment codes differ from neural_raw")
        if not np.array_equal(np.asarray(labels).astype(np.int64), np.asarray(d.labels).astype(np.int64)):
            raise GateError("E3 loader labels differ from the list labels")
        out[s] = {"codes": raw, "labels": np.asarray(d.labels).astype(np.int8),
                  "paths": np.asarray(tr._paths(d, cfg["dataset_root"]), dtype=np.str_)}
    return out, hashlib.sha256(blob).hexdigest(), int(rec["epoch"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--manifest", "--man-sha", "--dataset", "--features", "--out_dir"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        raise SystemExit(f"{a.out_dir} exists")
    if sha(a.manifest) != a.man_sha:
        raise SystemExit("manifest sha differs")
    man = json.load(open(a.manifest))
    eps = man["endpoints"][a.dataset]
    meta = json.load(open(os.path.join(a.features, "meta.json")))
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tr = load_trainer()
    tmp = a.out_dir + ".partial"; os.makedirs(tmp)
    rep = {"tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "trainer": TRAINER, "trainer_sha256": sha(TRAINER),
           "dataset": a.dataset, "features": os.path.realpath(a.features), "features_meta_sha256": sha(os.path.join(a.features, "meta.json")),
           "device": device, "created": time.strftime("%F %T %Z"), "endpoints": []}
    try:
        for ep in eps:
            t0 = time.time()
            out, ck, epoch = encode_endpoint(tr, ep, a.features, device, meta)
            d = os.path.join(tmp, ep["run_tag"]); os.makedirs(d)
            with open(os.path.join(d, "raw.npz"), "xb") as f:
                np.savez_compressed(f, q_bases=out["q"]["codes"], g_bases=out["g"]["codes"], q_paths=out["q"]["paths"], g_paths=out["g"]["paths"],
                         q_labels=out["q"]["labels"], g_labels=out["g"]["labels"])
            for s, nm in (("q", "query"), ("g", "db")):
                with open(os.path.join(d, f"extract_{nm}.npz"), "xb") as f:
                    np.savez_compressed(f, base_indices=out[s]["codes"].astype(np.int64), image_paths=out[s]["paths"],
                                        multi_hot_labels=out[s]["labels"])
            r = {"run_tag": ep["run_tag"], "method": ep["method"], "seed": ep["seed"], "epoch": epoch, "checkpoint_sha256_loaded": ck,
                 "n_query": int(len(out["q"]["codes"])), "n_db": int(len(out["g"]["codes"])), "seconds": round(time.time() - t0, 1),
                 "files": {n: sha(os.path.join(d, n)) for n in ("raw.npz", "extract_query.npz", "extract_db.npz")}}
            with open(os.path.join(d, "encode_report.json"), "x") as f:
                json.dump(r, f, indent=1)
            rep["endpoints"].append(r)
            print(json.dumps(r), flush=True)
    except GateError as e:
        print(f"[not-encode] REFUSED: {e}", file=sys.stderr)
        return 2
    with open(os.path.join(tmp, "encode_report.json"), "x") as f:
        json.dump(rep, f, indent=1)
    os.rename(tmp, a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
