"""(2026-12-03, NOT official stage) CLIP visual_global features of the official query + database rows, read from the remote image copy.

Feature definition = the substitute caches' visual_global (cache meta.json: backbone openai/clip-vit-base-patch16, revision
57c216476eefef5ab752ec549e440a49ae4ae5f3, canonical_transform Resize((224, 224)) bilinear, no crop, openai_clip normalization;
global = visual_projection(post_layernorm(last_hidden_state[:, 0])), stored float16). It is computed by the SAME functions the reviewed
CPDT / ROT remote route uses (stageCPDT/ROT remote_test_codes.Loader): stageS0/dense_clip.load_backbone + dense_clip.transform
(= extract_clip_features._default_transform(224)) and stageS1/build_s1_cache.packed_features (the cache builder's own function), glob
cast to float16. Images: /home/yschoi/remote_data_ailab/<DS>/<relpath> (the /data copy is unreadable). Nothing here trains or scores.

  not_features.py pc       --dataset DS --out PC.json [--rows 256] [--batch 64] [--workers 32]
      TRAINING rows only: a fixed sample (numpy default_rng(20261203), --rows of setting1/train.txt) re-extracted from the remote images
      and compared with the substitute cache's visual_global rows of the same relpaths. PASS iff every row: max |diff| <= 2e-3 (float16
      values) and cosine >= 0.9999, the extracted rows, the cache rows and both row statistics are finite (v2), the relpaths are in the
      cache, no decode failure. Exit 1 on FAIL (fail closed), 0 on PASS.
  not_features.py official --dataset DS --pc PC.json --out_dir DIR [--batch 64] [--workers 32]
      RELEASED RUN ONLY (opens setting1/test.txt and database.txt). Refuses unless PC.json is a PASS record of this dataset made by this
      tool (same tool sha). Rows: test.txt then database.txt, parsed exactly as CachedFeatureDataset._build_pathlist parses them; the
      cache rows are the unique relpaths in that order. Writes DIR/{image_ids.json, visual_global.f16.npy, meta.json} -- the layout
      CachedFeatureDataset reads (cache_dir=DIR) -- plus features_report.json. DIR must not exist. Any decode failure aborts.
The HF files opened while the backbone loads are recorded (audit hook) in both modes.
"""
import argparse
import hashlib
import json
import os
import sys
import time

WT = "/home/yschoi/gdna_textdiag"
TD = WT + "/result/analysis/textdiag_2026-10"
for p in (os.path.join(TD, "stageS1"), os.path.join(TD, "stageS0"), WT):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402

REMOTE = "/home/yschoi/remote_data_ailab"
DS_ROOT = "/home/yschoi/GroundedDNA/dataset"
CACHE = {"Flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f",
         "NUSWIDE": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "MSCOCO": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"}
PC_SEED, PC_MAX_ABS, PC_MIN_COS = 20261203, 2e-3, 0.9999
HF_OPENS = []


def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        if "/huggingface/" in p and p not in HF_OPENS:
            HF_OPENS.append(p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_list(path):
    """CachedFeatureDataset._build_pathlist parsing: strip, skip empty, relpath = first token, labels = the rest."""
    rel, lab = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rel.append(parts[0]); lab.append([int(x) for x in parts[1:]])
    return rel, lab


def remote_path(ds, relpath, remote=REMOTE):
    if not relpath.startswith("images/") or ".." in relpath.split("/"):
        raise ValueError(f"unexpected relpath {relpath!r}")
    return os.path.join(remote, ds, relpath)


def real_backend(device):
    """The reviewed remote route's functions (unchanged): dense_clip.load_backbone / transform, build_s1_cache.packed_features."""
    import torch
    import dense_clip as DC
    from build_s1_cache import packed_features
    for m in (DC,):
        assert os.path.realpath(m.__file__).startswith(TD + "/"), m.__file__
    bb = DC.load_backbone(device)
    tf = DC.transform()

    def glob_fn(pix):
        with torch.no_grad():
            return packed_features(bb, pix.to(device))[2].half().float().cpu().numpy()
    ident = {"dense_clip": os.path.realpath(DC.__file__), "dense_clip_sha256": sha(DC.__file__),
             "build_s1_cache": os.path.realpath(sys.modules["build_s1_cache"].__file__),
             "build_s1_cache_sha256": sha(sys.modules["build_s1_cache"].__file__),
             "commit_hash": getattr(bb.model.config, "_commit_hash", None), "name_or_path": getattr(bb.model.config, "_name_or_path", None)}
    return tf, glob_fn, ident


def extract(ds, relpaths, tf, glob_fn, batch, workers, remote=REMOTE):
    import torch
    from PIL import Image

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(relpaths)

        def __getitem__(self, i):
            return i, tf(Image.open(remote_path(ds, relpaths[i], remote)).convert("RGB"))
    out = np.zeros((len(relpaths), 512), dtype=np.float16); seen = np.zeros(len(relpaths), dtype=bool)
    dl = torch.utils.data.DataLoader(_DS(), batch_size=batch, shuffle=False, num_workers=workers, drop_last=False)
    for idx, pix in dl:
        g = glob_fn(pix)
        if g.shape != (len(idx), 512):
            raise RuntimeError(f"global feature shape {g.shape}")
        out[idx.numpy()] = g.astype(np.float16); seen[idx.numpy()] = True
    if not seen.all():
        raise RuntimeError(f"{int((~seen).sum())} rows not produced")
    return out


def pc_check(got, ref):
    g, r = got.astype(np.float32), ref.astype(np.float32)
    cos = (g * r).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(r, axis=1) + 1e-12)
    mx = np.abs(g - r).max(axis=1)
    # v2 (supervision e3): a NaN compares False, so a nonfinite input or statistic must fail on its own, not through the two counts.
    finite = {"got": bool(np.isfinite(g).all()), "reference": bool(np.isfinite(r).all()),
              "row_max_abs": bool(np.isfinite(mx).all()), "row_cosine": bool(np.isfinite(cos).all())}
    res = {"rows": int(len(g)), "max_abs": float(mx.max()), "min_cos": float(cos.min()), "mean_cos": float(cos.mean()),
           "frac_exact": float((g == r).mean()), "n_rows_over_abs": int((mx > PC_MAX_ABS).sum()), "n_rows_under_cos": int((cos < PC_MIN_COS).sum()),
           "finite": finite,
           "gate": f"got, reference, row max|diff| and row cosine all finite; every row max|diff| <= {PC_MAX_ABS} and cosine >= {PC_MIN_COS}"}
    reasons = [f"nonfinite {k}" for k, ok in finite.items() if not ok]
    if res["n_rows_over_abs"]:
        reasons.append(f"{res['n_rows_over_abs']} rows max|diff| > {PC_MAX_ABS}")
    if res["n_rows_under_cos"]:
        reasons.append(f"{res['n_rows_under_cos']} rows cosine < {PC_MIN_COS}")
    res["pass"] = bool(all(finite.values()) and res["n_rows_over_abs"] == 0 and res["n_rows_under_cos"] == 0)
    res["fail_reason"] = None if res["pass"] else "; ".join(reasons)
    return res


def mode_pc(a, backend=None, ds_root=DS_ROOT, cache=None, remote=REMOTE):
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    t0 = time.time()
    cache = cache or CACHE[a.dataset]
    rel, _ = parse_list(os.path.join(ds_root, a.dataset, "setting1", "train.txt"))
    pick = np.sort(np.random.default_rng(PC_SEED).choice(len(rel), size=min(a.rows, len(rel)), replace=False))
    sample = [rel[i] for i in pick]
    ids = json.load(open(os.path.join(cache, "image_ids.json"))); pos = {k: i for i, k in enumerate(ids)}
    missing = [s for s in sample if s not in pos]
    rec = {"mode": "pc", "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "dataset": a.dataset,
           "created": time.strftime("%F %T %Z"), "sample_rule": f"default_rng({PC_SEED}).choice(len(train.txt), {a.rows}), sorted",
           "train_list_rows": len(rel), "sample_rows": [int(i) for i in pick][:20], "cache": cache, "remote": remote,
           "missing_in_cache": missing[:20]}
    if missing:
        rec.update(pass_=False); rec["pass"] = False
    else:
        tf, glob_fn, ident = (backend or real_backend)("cuda" if _cuda() else "cpu")
        got = extract(a.dataset, sample, tf, glob_fn, a.batch, a.workers, remote)
        ref = np.load(os.path.join(cache, "visual_global.f16.npy"), mmap_mode="r")[[pos[s] for s in sample]]
        rec["backbone"] = ident; rec["hf_files_opened"] = list(HF_OPENS); rec["check"] = pc_check(got, np.asarray(ref))
        rec["pass"] = rec["check"]["pass"]
    rec.pop("pass_", None); rec["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"dataset": a.dataset, "pass": rec["pass"], "check": rec.get("check")}))
    return 0 if rec["pass"] else 1


def _cuda():
    import torch
    return torch.cuda.is_available()


def mode_official(a, backend=None, ds_root=DS_ROOT, remote=REMOTE):
    if os.path.exists(a.out_dir):
        raise SystemExit(f"{a.out_dir} exists")
    pc = json.load(open(a.pc))
    if not (pc.get("mode") == "pc" and pc.get("pass") is True and pc.get("dataset") == a.dataset
            and pc.get("tool_sha256") == sha(os.path.abspath(__file__))):
        raise SystemExit("refusing: no passing feature positive control of this dataset from this tool")
    t0 = time.time()
    lists = {s: os.path.join(ds_root, a.dataset, "setting1", f) for s, f in (("query", "test.txt"), ("database", "database.txt"))}
    parsed = {s: parse_list(p) for s, p in lists.items()}
    ids, seen = [], set()
    for s in ("query", "database"):
        for r in parsed[s][0]:
            if r not in seen:
                seen.add(r); ids.append(r)
    tf, glob_fn, ident = (backend or real_backend)("cuda" if _cuda() else "cpu")
    feats = extract(a.dataset, ids, tf, glob_fn, a.batch, a.workers, remote)
    tmp = a.out_dir + ".partial"
    os.makedirs(tmp)
    np.save(os.path.join(tmp, "visual_global.f16.npy"), feats)
    with open(os.path.join(tmp, "image_ids.json"), "x") as f:
        json.dump(ids, f)
    meta = {"N": len(ids), "D_proj": 512, "dtype": "float16", "backbone": "openai/clip-vit-base-patch16",
            "definition": "visual_projection(post_layernorm(last_hidden_state[:, 0])) via build_s1_cache.packed_features; "
                          "dense_clip.transform() = Resize((224, 224)) bilinear, no crop, openai_clip normalization; float16",
            "rows": "setting1 test.txt rows then database.txt rows (unique relpaths, list order)", "remote": remote,
            "n_query": len(parsed["query"][0]), "n_database": len(parsed["database"][0]),
            "n_shared_query_database": len(parsed["query"][0]) + len(parsed["database"][0]) - len(ids),
            "lists": {s: {"path": p, "sha256": sha(p)} for s, p in lists.items()},
            "pc": {"path": os.path.realpath(a.pc), "sha256": sha(a.pc)}, "backbone_identity": ident, "hf_files_opened": list(HF_OPENS),
            "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "created": time.strftime("%F %T %Z"),
            "seconds": round(time.time() - t0, 1), "n_failed_image_decode": 0}
    with open(os.path.join(tmp, "meta.json"), "x") as f:
        json.dump(meta, f, indent=1)
    os.rename(tmp, a.out_dir)
    print(json.dumps({k: meta[k] for k in ("N", "n_query", "n_database", "n_shared_query_database", "seconds")}))
    return 0


def main(argv=None):
    sys.addaudithook(_hook)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pc", "official")); ap.add_argument("--dataset", required=True, choices=sorted(CACHE))
    ap.add_argument("--out"); ap.add_argument("--out_dir"); ap.add_argument("--pc"); ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    if a.mode == "pc":
        if not a.out:
            raise SystemExit("--out is required")
        return mode_pc(a)
    if not (a.out_dir and a.pc):
        raise SystemExit("--out_dir and --pc are required")
    return mode_official(a)


if __name__ == "__main__":
    sys.exit(main())
