"""NF extraction: run ONE manifest-listed baseline checkpoint (P0s1, seed 42, 30 bit) on dataset ds's SR-cache global
features (substitute features) for the SR population (validation queries / opt_train gallery, copied from our CURRENT_<ds>_s42
code file) and save pre-sign values and bits. COCO is accepted only for the manifest's control entry.

Differences from the audited srb_extract.py (COCO): dataset-aware guards/config/identity (nf_common); EVERY input has an
expected sha256 recorded in the manifest (checkpoint, features, meta, image ids, template) and is read once and checked on
the bytes used; split membership is checked against the cache's opt_train / train_all rows and the train-split bound, and the
official ID lists are not opened here. Model building and the forward loop are srb_extract.run_model / base_model's builder.
Usage: nf_extract.py --manifest M.json --dataset nus|flickr|coco --method NAME --role estar|final|control --out OUT.npz
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nf_common as N  # noqa: E402
C, D, SC = N.C, N.D, N.SC
import srb_extract as X  # noqa: E402  (run_model, margin_summary; audited COCO extractor, imported read-only)

POP_KEYS = X.POP_KEYS


def entry_for(man, ds, method, role):
    """ds coco: only the manifest's control rows (cibhash estar / final). nus / flickr: listed manifest rows only."""
    if ds == "coco":
        c = man["control"]
        e = c["rows"].get(f"{method}_{role}")
        if e is None:
            raise C.SRBError(f"coco is allowed only for the control rows, not {method}/{role}")
        return ({"status": "listed", "epoch": e["epoch"], "path": e["path"], "sha256": e["sha256"]},
                c["substitute_features"], {"path": c["template"], "sha256": c["template_sha256"]})
    if ds not in N.DATASETS:
        raise C.SRBError(f"dataset {ds!r} is not allowed")
    dsm = man["datasets"][ds]
    m = dsm["methods"].get(method)
    if m is None:
        raise C.SRBError(f"{method} not in the {ds} manifest")
    e = m.get(role)
    if not isinstance(e, dict) or e.get("status") != "listed":
        raise C.SRBError(f"{method}/{ds}/{role} is not a listed checkpoint ({e if not isinstance(e, dict) else e.get('status')})")
    return e, dsm["substitute_features"], dsm["template"]


def state_digest(model):
    """sha256 over every parameter and buffer (name, dtype, shape, bytes) of the built model."""
    import torch
    h = __import__("hashlib").sha256()
    sd = model.state_dict() if hasattr(model, "state_dict") else {}
    for k in sorted(sd):
        t = sd[k]
        if isinstance(t, torch.Tensor):
            a = t.detach().cpu().contiguous()
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(str(tuple(a.shape)).encode())
            h.update(a.numpy().tobytes() if a.dtype != torch.bfloat16 else a.float().numpy().tobytes())
    return h.hexdigest(), len(sd)


def load_population(template_raw, image_ids, opt_rows, all_rows, ds):
    z = dict(np.load(io.BytesIO(template_raw)))
    for k in ("q_rows", "g_rows", "q_paths", "g_paths", "q_labels", "g_labels"):
        if k not in z:
            raise C.SRBError(f"template lacks {k}")
    paths, _ = D.train_split(ds)
    SC.check_internal(z, paths, D.DS_ROOT[ds], "template")
    qc = N.cache_rows_for_paths(z["q_paths"], image_ids, ds)
    gc = N.cache_rows_for_paths(z["g_paths"], image_ids, ds)
    C.check_split_membership(qc, gc, opt_rows, all_rows)
    if (len(qc), len(gc)) != N.POP_SIZE[ds]:
        raise C.SRBError(f"{ds}: population {len(qc)}/{len(gc)} != {N.POP_SIZE[ds]}")
    return {k: z[k] for k in ("q_rows", "g_rows", "q_paths", "g_paths", "q_labels", "g_labels")}, qc, gc


def extract(man, ds, method, role, out, threads=8, batch=512, builder=None, loader=None):
    t0 = time.time()
    if os.path.exists(out) or os.path.exists(os.path.splitext(out)[0] + ".json"):
        raise C.SRBError(f"{out} (or its sidecar) exists; nothing is overwritten")
    e, sub, tmpl = entry_for(man, ds, method, role)
    meta = json.loads(C.read_checked(sub["meta"], sub["meta_sha256"], "meta.json"))
    ident = N.check_identity(meta, ds)
    image_ids = json.loads(C.read_checked(sub["image_ids"], sub["image_ids_sha256"], "image_ids.json"))
    opt_rows = np.load(io.BytesIO(C.read_checked(sub["opt_train_rows"], sub["opt_train_rows_file_sha256"], "opt_train_rows")))
    all_rows = np.load(io.BytesIO(C.read_checked(sub["train_all_rows"], sub["train_all_rows_file_sha256"], "train_all_rows")))
    for key, arr in (("opt_train_rows_sha256", opt_rows), ("train_all_rows_sha256", all_rows)):
        if key in sub and C.sha_rows(arr) != sub[key]:
            raise C.SRBError(f"{key} mismatch")
    template_raw = C.read_checked(tmpl["path"], tmpl["sha256"], "template")
    pop, qc, gc = load_population(template_raw, image_ids, opt_rows, all_rows, ds)
    feat_raw = C.read_checked(sub["path"], sub["sha256"], "features")
    feats = np.load(io.BytesIO(feat_raw))
    if feats.shape != (N.N_CACHE[ds], C.D_IN) or feats.dtype != np.float16:
        raise C.SRBError(f"feature array {feats.shape} {feats.dtype} != ({N.N_CACHE[ds]}, {C.D_IN}) float16")
    ckpt = N.guard_checkpoint(e["path"], ds)
    ck_raw = C.read_checked(ckpt, e["sha256"], "checkpoint")
    if loader is None:
        import torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        loader = lambda raw: torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)   # noqa: E731
    if builder is None:
        sys.path.insert(0, C.GD)
        from baseline.base_model import build_model_from_checkpoint_payload
        builder = lambda payload: build_model_from_checkpoint_payload(payload, d_in=C.D_IN, device="cpu")  # noqa: E731
    payload = loader(ck_raw)
    cfg = N.check_config(payload.get("config", {}), method, ds)
    model = builder(payload)
    model.eval()
    digest_before, n_tensors = state_digest(model)
    zq = X.run_model(model, feats, qc, batch)
    zg = X.run_model(model, feats, gc, batch)
    digest_after, _ = state_digest(model)
    if digest_after != digest_before:
        raise C.SRBError("model state changed during the forward (state digest before != after)")
    res = {**pop, "q_cache_rows": qc, "g_cache_rows": gc, "q_z": zq, "g_z": zg,
           "q_bits": C.native_bits(zq), "g_bits": C.native_bits(zg),
           "q_bits_gt0": C.gt0_bits(zq), "g_bits_gt0": C.gt0_bits(zg)}
    side = {"label": N.LABEL, "dataset": ds, "method": method, "role": role, "epoch": e.get("epoch"),
            "checkpoint": ckpt, "checkpoint_sha256": e["sha256"], "checkpoint_sha256_status": "matches the manifest record",
            "config": cfg, "features": sub["path"], "features_sha256": sub["sha256"], "features_identity": ident,
            "image_ids_sha256": sub["image_ids_sha256"], "meta_sha256": sub["meta_sha256"],
            "template": tmpl["path"], "template_sha256": tmpl["sha256"],
            "rules": {"q_bits/g_bits": "native: sign then 0 -> +1 (bit = z >= 0)", "q_bits_gt0/g_bits_gt0": "z > 0"},
            "margin": {"query": X.margin_summary(zq), "gallery": X.margin_summary(zg)},
            "n_query": int(len(qc)), "n_gallery": int(len(gc)),
            "state_digest": {"before": digest_before, "after": digest_after, "n_tensors": n_tensors, "equal": True},
            "device": "cpu",
            "tool_sha256": {"nf_extract": C.sha(os.path.abspath(__file__)), "nf_common": C.sha(N.__file__),
                            "srb_extract": C.sha(X.__file__), "srb_common": C.sha(C.__file__)}}
    tmp = out + ".tmp.npz"
    np.savez(tmp, **res)
    side["npz_sha256"] = C.sha(tmp)
    side["seconds"] = round(time.time() - t0, 1)
    os.replace(tmp, out)
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    return side


def control_compare(out_npz, man, row):
    """A control output must equal the audited extract14 file of that row, array by array (bitwise)."""
    c = man["control"]["rows"][row]
    ref_raw = C.read_checked(c["expected_npz"], c["expected_npz_sha256"], "control reference")
    ref = dict(np.load(io.BytesIO(ref_raw)))
    got = dict(np.load(out_npz))
    keys = ("q_z", "g_z", "q_bits", "g_bits", "q_bits_gt0", "g_bits_gt0", "q_rows", "g_rows", "q_cache_rows", "g_cache_rows",
            "q_labels", "g_labels")
    res = {}
    for k in keys:
        a, b = ref.get(k), got.get(k)
        res[k] = bool(a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype and
                      a.tobytes() == b.tobytes())
    for k in ("q_paths", "g_paths"):
        res[k] = bool([str(x) for x in ref[k]] == [str(x) for x in got[k]])
    return {"arrays_equal": res, "pass": all(res.values())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest_sha256", required=True)
    ap.add_argument("--dataset", required=True, choices=N.ALL_DS)
    ap.add_argument("--method", required=True)
    ap.add_argument("--role", required=True, choices=("estar", "final"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args(argv)
    deps = C.production_modules()
    import torch
    if torch.cuda.is_available():
        raise C.SRBError("CPU only: a CUDA device is visible (the runner sets CUDA_VISIBLE_DEVICES='')")
    man = json.loads(C.read_checked(a.manifest, a.manifest_sha256, "manifest"))
    side = extract(man, a.dataset, a.method, a.role, a.out, a.threads, a.batch)
    side["dependencies"] = deps
    side["import_trace"] = N.import_trace()
    if a.dataset == "coco":
        side["control_compare"] = control_compare(a.out, man, f"{a.method}_{a.role}")
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    print(json.dumps({k: side.get(k) for k in ("dataset", "method", "role", "epoch", "npz_sha256", "seconds")}))
    if a.dataset == "coco" and not side["control_compare"]["pass"]:
        print(f"[nf-extract] CONTROL FAILED: {side['control_compare']['arrays_equal']}", flush=True)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
