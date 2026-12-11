"""SRB-s42 extraction: run ONE manifest-listed baseline checkpoint on the SR cache's global features (substitute features)
for the SR population (validation queries / opt_train gallery, copied from the CURRENT s42 code file), save pre-sign
values and bits. Execution needs a separate supervision clearance; this file is prepared and tested on fakes only.

Refuses (exit != 0, nothing final written): a checkpoint not in the manifest or under a forbidden path; a sha256 that
differs from a recorded one; a checkpoint config that is not method / 30 bit / seed 42 / val ratio .1 / val seed 42; a
population whose rows are not exactly validation (queries) and opt_train (gallery); non-finite or mis-shaped outputs; an
existing output.
Saved npz: q_rows g_rows q_paths g_paths q_labels g_labels (copied from the template), q_cache_rows g_cache_rows,
q_z g_z float32 [N, 30] (pre-sign), q_bits g_bits uint8 (native rule z >= 0, i.e. sign with 0 -> +1),
q_bits_gt0 g_bits_gt0 uint8 (z > 0). Sidecar OUT.json: identities, rules, exact-zero counts, |z| margin quantiles
(output-space observation, not a bound).
Usage: srb_extract.py --manifest M.json --method NAME --role estar|final --out OUT.npz [--threads 8] [--batch 512]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402
import sr_data as D  # noqa: E402
import sr_score as SC  # noqa: E402

POP_KEYS = ("q_rows", "g_rows", "q_paths", "g_paths", "q_labels", "g_labels")
MARGIN_Q = (0.0, 0.001, 0.01, 0.05, 0.5)


def manifest_entry(man, method, role):
    ms = man.get("methods", {})
    if method not in ms:
        raise C.SRBError(f"method {method!r} not in the manifest")
    e = ms[method].get(role)
    if not isinstance(e, dict) or e.get("status") != "listed":
        raise C.SRBError(f"{method}/{role} is not a listed checkpoint ({e if not isinstance(e, dict) else e.get('status')})")
    return e


def check_config(cfg, method):
    want = {"bit": 30, "seed": 42, "val_split_ratio": 0.1, "val_split_seed": 42}
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    if str(cfg.get("method")) not in C.NAMES[method][3]:
        bad["method"] = cfg.get("method")
    ds = cfg.get("dataset")
    if ds is not None and str(ds).lower() not in ("mscoco", "coco"):
        bad["dataset"] = ds
    if bad:
        raise C.SRBError(f"checkpoint config mismatch: {bad}")
    return {k: cfg.get(k) for k in ("method", "bit", "seed", "val_split_ratio", "val_split_seed", "max_epoch", "dataset",
                                     "cache_dir")}


def load_population(template_path, image_ids, opt_rows, all_rows):
    z = dict(np.load(C.guard_path(template_path, "template")))
    for k in POP_KEYS:
        if k not in z:
            raise C.SRBError(f"template lacks {k}")
    paths, _ = D.train_split("coco")
    q, g = SC.check_internal(z, paths, D.DS_ROOT["coco"], "template")
    official = D.official_paths("coco")
    canon = SC.canonical_paths(list(z["q_paths"]) + list(z["g_paths"]), D.DS_ROOT["coco"])
    if set(canon) & official:
        raise C.SRBError("template population touches official rows")
    qc = C.cache_rows_for_paths(z["q_paths"], image_ids)
    gc = C.cache_rows_for_paths(z["g_paths"], image_ids)
    C.check_split_membership(qc, gc, opt_rows, all_rows)
    return {k: z[k] for k in POP_KEYS}, qc, gc


def run_model(model, feats, rows, batch):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            x = torch.from_numpy(np.asarray(feats[rows[i:i + batch]], dtype=np.float32))
            z = model(x)["continuous_code"]
            out.append(z.detach().cpu().numpy().astype(np.float32))
    z = np.concatenate(out) if out else np.zeros((0, C.N_BITS), np.float32)
    if z.shape != (len(rows), C.N_BITS):
        raise C.SRBError(f"pre-sign shape {z.shape} != ({len(rows)}, {C.N_BITS})")
    if not np.isfinite(z).all():
        raise C.SRBError(f"{int((~np.isfinite(z)).sum())} non-finite pre-sign values")
    return z


def margin_summary(z):
    a = np.abs(z.astype(np.float64)).ravel()
    return {"quantiles_abs_z": {str(p): float(np.quantile(a, p)) for p in MARGIN_Q}, "exact_zero": int((z == 0).sum()),
            "note": "output-space observation; input |dx| does not bound |dz|"}


def extract(man, method, role, out, threads=8, batch=512, builder=None, loader=None, features=None):
    """builder(payload) -> model; loader(path) -> payload. Injected only by tests (fakes); defaults are the real ones."""
    t0 = time.time()
    if os.path.exists(out) or os.path.exists(os.path.splitext(out)[0] + ".json"):
        raise C.SRBError(f"{out} (or its sidecar) exists; nothing is overwritten")
    e = manifest_entry(man, method, role)
    ckpt = C.guard_checkpoint(e["path"])
    ck_sha = C.sha(ckpt)
    rec = e.get("recorded_sha256")
    if rec not in (None, "pending") and rec != ck_sha:
        raise C.SRBError(f"checkpoint sha256 {ck_sha} != recorded {rec}")
    sub = man["substitute_features"]
    feat_path = C.guard_path(features or sub["path"], "features")
    ids_path = C.guard_path(sub["image_ids"], "image_ids")
    with open(ids_path) as f:
        image_ids = json.load(f)
    opt_rows = np.load(C.guard_path(sub["opt_train_rows"], "opt_train_rows"))
    all_rows = np.load(C.guard_path(sub["train_all_rows"], "train_all_rows"))
    for key, arr in (("opt_train_rows_sha256", opt_rows), ("train_all_rows_sha256", all_rows)):
        if sub.get(key) and C.sha_rows(arr) != sub[key]:
            raise C.SRBError(f"{key} mismatch")
    pop, qc, gc = load_population(man["template"]["path"], image_ids, opt_rows, all_rows)
    feats = np.load(feat_path, mmap_mode="r")
    if feats.ndim != 2 or feats.shape[1] != C.D_IN:
        raise C.SRBError(f"feature shape {feats.shape}")
    if loader is None:
        import torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        loader = lambda p: torch.load(p, map_location="cpu", weights_only=False)   # noqa: E731
    if builder is None:
        sys.path.insert(0, C.GD)
        from baseline.base_model import build_model_from_checkpoint_payload
        builder = lambda payload: build_model_from_checkpoint_payload(payload, d_in=C.D_IN, device="cpu")  # noqa: E731
    payload = loader(ckpt)
    cfg = check_config(payload.get("config", {}), method)
    model = builder(payload)
    model.eval()
    zq = run_model(model, feats, qc, batch)
    zg = run_model(model, feats, gc, batch)
    res = {**pop, "q_cache_rows": qc, "g_cache_rows": gc, "q_z": zq, "g_z": zg,
           "q_bits": C.native_bits(zq), "g_bits": C.native_bits(zg),
           "q_bits_gt0": C.gt0_bits(zq), "g_bits_gt0": C.gt0_bits(zg)}
    side = {"label": C.LABEL, "method": method, "role": role, "epoch": e.get("epoch"),
            "checkpoint": ckpt, "checkpoint_sha256": ck_sha, "recorded_sha256": rec,
            "recorded_sha256_match": (None if rec in (None, "pending") else True),
            "config": cfg, "protocol_last_epoch": ((int(cfg["max_epoch"]) - 1) if isinstance(cfg.get("max_epoch"), int) else None),
            "is_protocol_last_epoch": ((e.get("epoch") == int(cfg["max_epoch"]) - 1) if isinstance(cfg.get("max_epoch"), int) else None),
            "features": feat_path, "features_sha256": C.sha(feat_path),
            "template": man["template"]["path"], "template_sha256": C.sha(man["template"]["path"]),
            "rules": {"q_bits/g_bits": "native: sign then 0 -> +1 (bit = z >= 0)", "q_bits_gt0/g_bits_gt0": "z > 0"},
            "margin": {"query": margin_summary(zq), "gallery": margin_summary(zg)},
            "n_query": int(len(qc)), "n_gallery": int(len(gc)),
            "tool_sha256": {"srb_extract": C.sha(os.path.abspath(__file__)), "srb_common": C.sha(C.__file__)},
            "seconds": None}
    tmp = out + ".tmp.npz"
    np.savez(tmp, **res)
    side["npz_sha256"] = C.sha(tmp)
    side["seconds"] = round(time.time() - t0, 1)
    os.replace(tmp, out)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    return side


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--role", required=True, choices=("estar", "final"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args(argv)
    man = C.load_json(a.manifest)
    side = extract(man, a.method, a.role, a.out, a.threads, a.batch)
    print(json.dumps({k: side[k] for k in ("method", "role", "epoch", "checkpoint_sha256", "npz_sha256", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
