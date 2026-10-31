"""Test-path preparation for the v6 text-path settings (plan v4 §000 final step, 2026-10-29).

The v6 runs read a packed visual cache ([residual | dense] along the last axis, H_v 1536) that exists for the TRAINING images only; a dense
cache for the official query / database images would need ~70 GB (COCO) and ~116 GB (NUS). This tool streams instead: each batch comes from
the full source cache (row mapping, labels, image paths; all splits, /data/.../<ds>_clip_tokens); the residual half, the dense half and the
global feature are computed on the GPU from the batch's own images in ONE forward with the same math and transform as the cache builder
(stageS1/build_s1_cache.packed_features, extract_clip_features._default_transform(224)) and cast to float16 like the cache (the v6 cache's
residual half was recomputed by that builder, not copied from the source cache: first PC run 17:29, residual max |diff| .031 vs the source
tokens, dense half exact); the trainer's own encode_split / _mid_train_eval consume the batches unchanged. Only codes are kept.

Modes
  --mode pc       positive controls on TRAINING rows (no official split is constructed):
                  PC1 packed tokens of the first --pc_rows training items == the dense v6 cache's tokens for the same items;
                  PC2 the trainer's _mid_train_eval on the val split (val_query vs opt-train db), fed by this tool, reproduces the run's
                      logged final eval mAP@R and unique-code ratio.
  --mode encode   codes of the official query and database splits for one or more finished runs of the same dataset, saved as
                  <out_dir>/<run name>/extract_{query,db}.npz (encode_split format). NO retrieval metric is computed in this mode;
                  scoring the official test is a separate, user-gated step. --limit K encodes only the first K items of each split
                  (path smoke).
Usage: dense_test_codes.py --mode pc --run <epoch or run dir> --out PC.json
       dense_test_codes.py --mode encode --runs <dir> [<dir> ...] --out_dir OUT [--limit K]
"""
import argparse, json, os, sys, time

WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(TD, "stageS0")); sys.path.insert(0, os.path.join(TD, "stageS1"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules first
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
import dense_clip as DC                                     # noqa: E402
from build_s1_cache import packed_features                  # noqa: E402
from PIL import Image                                       # noqa: E402

for _m in (MS, DL, TR, EX):
    assert _m.__file__.startswith(WT + "/"), _m.__file__
DSKEY = {"mscoco": "mscoco", "nuswide": "nuswide", "flickr25k": "flickr25k"}


class WithPix(torch.utils.data.Dataset):
    """The source-cache item plus the plain-view image tensor of its own image path."""
    def __init__(self, base):
        self.base, self.tf = base, DC.transform()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = dict(self.base[i])
        it["pix"] = self.tf(Image.open(it["image_path"]).convert("RGB"))
        return it


class DenseLoader:
    """Iterable with a .dataset like a DataLoader; yields batches whose cached_visual_tokens_raw is [residual | dense] (float16 values)."""
    def __init__(self, base, bb, dev, batch, workers):
        self.dataset, self.bb, self.dev = base, bb, dev
        self.dl = torch.utils.data.DataLoader(WithPix(base), batch_size=batch, shuffle=False, num_workers=workers, drop_last=False)

    def __iter__(self):
        for b in self.dl:
            assert b["cached_visual_tokens_raw"].shape[-1] == 768, b["cached_visual_tokens_raw"].shape   # source cache = residual half only
            with torch.no_grad():
                res, dense, glob = packed_features(self.bb, b.pop("pix").to(self.dev))
            b["cached_visual_tokens_raw"] = torch.cat([res.half().float(), dense.half().float()], dim=-1)
            b["cached_visual_global"] = glob.half().float()
            yield b


def load_run(d, dev):
    args = parse_args_txt(os.path.join(d, "args.txt")); args.device = dev; args.lambda_mec = 0.0
    assert args.hash_target_mode == "siglip_cos" and not bool(getattr(args, "use_gumbel_softmax", False)), d
    model = MS.SigLIP2SemanticOTModel(args)
    ck = os.path.join(d, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys + res.unexpected_keys if "backbone." not in k]
    assert not bad, bad[:5]
    resolved = apply_inference_epoch(model, ck, args)
    return args, model.to(dev).eval(), getattr(resolved, "epoch", None)


def source_cache_of(args):
    m = json.load(open(os.path.join(args.siglip2_feature_cache_dir, "meta.json")))
    src = m["source_cache"]; assert os.path.isdir(src), src
    return src, m


def datasets(args, src, train):
    kw = dict(setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"), return_index=True,
              qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), force_pixel_decode=False)
    if train:
        return DL.load_dataset(args.dataset_dir, args.dataset, load_train=True, load_database=False, load_test=False,
                               siglip2_feature_cache_dir=src, **kw)[0]
    _, q, db = DL.load_dataset(args.dataset_dir, args.dataset, load_train=False, load_database=True, load_test=True,
                               siglip2_feature_cache_dir=src, **kw)
    return q, db


def mode_pc(a, dev, bb):
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    from evaluation_siglip2 import resolve_map_at_r
    args, model, ep = load_run(a.run, dev); src, meta = source_cache_of(args)
    tr_src = datasets(args, src, train=True)
    tr_dense = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                               test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                               siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)[0]
    assert len(tr_src) == len(tr_dense)
    idx = list(range(min(a.pc_rows, len(tr_src))))
    paths_same = all(tr_src[i]["image_path"] == tr_dense[i]["image_path"] for i in idx)
    bs = list(DenseLoader(Subset(tr_src, idx), bb, dev, a.batch, a.workers))
    got = torch.cat([b["cached_visual_tokens_raw"].cpu() for b in bs]); gg = torch.cat([b["cached_visual_global"].cpu() for b in bs])
    ref = torch.stack([tr_dense[i]["cached_visual_tokens_raw"].float() for i in idx]); rg = torch.stack([tr_dense[i]["cached_visual_global"].float() for i in idx])
    d = (got - ref).abs(); cos = torch.nn.functional.cosine_similarity(got.flatten(1), ref.flatten(1), dim=1)
    pc1 = {"rows": len(idx), "paths_same": paths_same, "max_abs_residual_half": float(d[..., :768].max()), "max_abs_dense_half": float(d[..., 768:].max()),
           "frac_exact": float((d == 0).float().mean()), "min_row_cos": float(cos.min()), "max_abs_global": float((gg - rg).abs().max()),
           "frac_exact_global": float(((gg - rg) == 0).float().mean())}
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(tr_src), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    mk = lambda ix: DenseLoader(Subset(tr_src, ix.tolist()), bb, dev, a.batch, a.workers)
    t0 = time.time()
    ret, col = TR._mid_train_eval(model, mk(val_idx), dev, distance_mode=str(getattr(args, "dna_distance_mode", "base")),
                                  codebook_size=int(getattr(args, "codebook_size", 32)), map_at_r=resolve_map_at_r(args.dataset), db_loader=mk(opt_idx))
    import csv
    run = a.run if os.path.exists(os.path.join(a.run, "log.csv")) else os.path.dirname(os.path.dirname(a.run.rstrip("/")))
    rows = {int(r["epoch"]): r for r in csv.DictReader(open(os.path.join(run, "log.csv")))}
    lg = rows[int(ep)] if ep is not None and int(ep) in rows else rows[max(rows)]
    pc2 = {"epoch": ep, "n_val": int(len(val_idx)), "n_db": int(len(opt_idx)), "tool_mAP_at_R": ret.get("mAP_at_R"), "logged_mAP_at_R": float(lg["eval_mAP_at_R"]),
           "tool_unique": col["unique_code_ratio"], "logged_unique": float(lg["eval_unique_code_ratio"]), "seconds": round(time.time() - t0, 1)}
    pc2["abs_diff_mAP_at_R"] = abs(pc2["tool_mAP_at_R"] - pc2["logged_mAP_at_R"]); pc2["abs_diff_unique"] = abs(pc2["tool_unique"] - pc2["logged_unique"])
    ok = (paths_same and pc1["max_abs_residual_half"] <= 2e-3 and pc1["max_abs_dense_half"] <= 2e-3 and pc1["max_abs_global"] <= 2e-3
          and pc1["min_row_cos"] > 0.99999 and pc2["abs_diff_mAP_at_R"] < 1e-3 and pc2["abs_diff_unique"] < 2e-3)
    out = {"mode": "pc", "run": a.run, "source_cache": src, "dense_cache": args.siglip2_feature_cache_dir, "PC1": pc1, "PC2": pc2, "pass": bool(ok)}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1)); return 0 if ok else 1


def mode_encode(a, dev, bb):
    from torch.utils.data import Subset
    runs = [load_run(d, dev) for d in a.runs]
    srcs = {source_cache_of(r[0])[0] for r in runs}; dsets = {r[0].dataset for r in runs}
    assert len(srcs) == 1 and len(dsets) == 1, (srcs, dsets)
    src = srcs.pop(); q, db = datasets(runs[0][0], src, train=False)
    os.environ.setdefault("TQDM_DISABLE", "1")
    names = [os.path.basename(os.path.dirname(os.path.dirname(d.rstrip("/")))) + "__" + os.path.basename(d.rstrip("/")) for d in a.runs]
    rep = {"mode": "encode", "runs": a.runs, "source_cache": src, "limit": a.limit, "splits": {}}
    for split, ds in (("query", q), ("db", db)):
        base = Subset(ds, list(range(min(a.limit, len(ds))))) if a.limit else ds
        acc = [[] for _ in runs]; t0 = time.time(); n = 0
        for b in DenseLoader(base, bb, dev, a.batch, a.workers):
            one = type("OneBatch", (), {"dataset": range(b["cached_visual_tokens_raw"].shape[0]), "__iter__": lambda self, b=b: iter([b])})()
            for k, (_, model, _) in enumerate(runs):
                acc[k].append(EX.encode_split(model, one, dev, split_name=split))
            n += b["cached_visual_tokens_raw"].shape[0]
        for k, nm in enumerate(names):
            o = {key: np.concatenate([x[key] for x in acc[k]]) for key in acc[k][0]}
            od = os.path.join(a.out_dir, nm); os.makedirs(od, exist_ok=True)
            np.savez(os.path.join(od, f"extract_{split}.npz"), **o)
        rep["splits"][split] = {"items": n, "dataset_len": len(ds), "seconds": round(time.time() - t0, 1)}
        print(split, rep["splits"][split], flush=True)
    os.makedirs(a.out_dir, exist_ok=True); json.dump(rep, open(os.path.join(a.out_dir, "encode_report.json"), "w"), indent=1); return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pc", "encode"]); ap.add_argument("--run"); ap.add_argument("--runs", nargs="+")
    ap.add_argument("--out"); ap.add_argument("--out_dir"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pc_rows", type=int, default=64); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; bb = DC.load_backbone(dev)
    sys.exit(mode_pc(a, dev, bb) if a.mode == "pc" else mode_encode(a, dev, bb))


if __name__ == "__main__":
    main()
