"""(2026-11-30) stageT/dense_test_codes.py with ONE change: items come from the setting1 lists (DL.ImgRtvDataset, the class the source-cache
path also uses; img_paths / img_labels, nothing decoded by it) and images are opened from the remote copy /home/yschoi/remote_data_ailab/<DS>/images
(same relative path), because /data now returns Input/output error for the v6prov source caches and the MSCOCO images. The image_path string
stored in the codes stays the original <dataset_dir>/<DS>/images/... string. Tokens, global feature, model loading, encode_split and the npz
layout are the unchanged dense_test_codes functions (packed_features, load_run, EX.encode_split).
Modes
  --mode pc      TRAINING rows only (no official split): PC1 first --pc_rows train items: paths equal the /home dense cache's, recomputed
                 [residual | dense] tokens and global equal the dense cache (same thresholds as dense_test_codes PC1); PC2 the trainer's
                 _mid_train_eval on the run's val split (val vs opt-train db) fed by this path reproduces the run's logged eval mAP@R / unique.
  --mode encode  codes of the official query and database splits (codes only, no metric), same layout as dense_test_codes --mode encode."""
import argparse, json, os, sys, time
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; sys.path.insert(0, os.path.join(TD, "stageT"))
import dense_test_codes as DTC                                     # noqa: E402  (its own sys.path + worktree-module asserts)
import numpy as np, torch                                          # noqa: E402
from PIL import Image                                              # noqa: E402
DL, TR, EX, DC = DTC.DL, DTC.TR, DTC.EX, DTC.DC
REMOTE = "/home/yschoi/remote_data_ailab"
DSDIR = {"MSCOCO": "MSCOCO", "NUSWIDE": "NUSWIDE", "Flickr25k": "Flickr25k"}


def remote_of(path, dataset_dir, ds):
    pre = os.path.join(dataset_dir, ds, "images") + "/"
    assert str(path).startswith(pre), (path, pre)
    return os.path.join(REMOTE, DSDIR[ds], "images", str(path)[len(pre):])


class ListDS(torch.utils.data.Dataset):
    """label / idx / image_path exactly as ImgRtvDataset.__getitem__ gives them (label = img_labels row), plus pix from the remote image."""
    def __init__(self, args, mode):
        self.base = DL.ImgRtvDataset(os.path.join(args.dataset_dir, args.dataset), img_transform=None, mode=mode, setting_name="setting1",
                                     return_index=True, qwen_text_cache_path=None, siglip2_feature_cache_dir=None)
        self.dd, self.ds, self.tf = args.dataset_dir, args.dataset, DC.transform()

    def __len__(self):
        return len(self.base.img_paths)

    def __getitem__(self, i):
        p = str(self.base.img_paths[i])
        return {"label": torch.as_tensor(self.base.img_labels[i]), "idx": self.base.index_table[i], "image_path": p,
                "pix": self.tf(Image.open(remote_of(p, self.dd, self.ds)).convert("RGB"))}


class Loader:
    """DTC.DenseLoader without the source cache: cached_visual_tokens_raw = [residual | dense], cached_visual_global (float16 values)."""
    def __init__(self, base, bb, dev, batch, workers):
        self.dataset, self.bb, self.dev = base, bb, dev
        self.dl = torch.utils.data.DataLoader(base, batch_size=batch, shuffle=False, num_workers=workers, drop_last=False)

    def __iter__(self):
        for b in self.dl:
            with torch.no_grad():
                res, dense, glob = DTC.packed_features(self.bb, b.pop("pix").to(self.dev))
            b["cached_visual_tokens_raw"] = torch.cat([res.half().float(), dense.half().float()], dim=-1)
            b["cached_visual_global"] = glob.half().float()
            yield b


def mode_pc(a, dev, bb):
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    from evaluation_siglip2 import resolve_map_at_r
    import csv
    args, model, ep = DTC.load_run(a.run, dev)
    tr = ListDS(args, "train")
    tr_dense = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                               test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                               siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)[0]
    assert len(tr) == len(tr_dense), (len(tr), len(tr_dense))
    idx = list(range(min(a.pc_rows, len(tr))))
    paths_same = all(str(tr.base.img_paths[i]) == tr_dense[i]["image_path"] for i in idx)
    labels_same = bool(np.array_equal(np.asarray(tr.base.img_labels), np.asarray(tr_dense.img_labels)))
    bs = list(Loader(Subset(tr, idx), bb, dev, a.batch, a.workers))
    got = torch.cat([b["cached_visual_tokens_raw"].cpu() for b in bs]); gg = torch.cat([b["cached_visual_global"].cpu() for b in bs])
    ref = torch.stack([tr_dense[i]["cached_visual_tokens_raw"].float() for i in idx]); rg = torch.stack([tr_dense[i]["cached_visual_global"].float() for i in idx])
    d = (got - ref).abs(); cos = torch.nn.functional.cosine_similarity(got.flatten(1), ref.flatten(1), dim=1)
    pc1 = {"rows": len(idx), "paths_same": paths_same, "train_labels_same": labels_same, "max_abs_residual_half": float(d[..., :768].max()),
           "max_abs_dense_half": float(d[..., 768:].max()), "frac_exact": float((d == 0).float().mean()), "min_row_cos": float(cos.min()),
           "max_abs_global": float((gg - rg).abs().max()), "frac_exact_global": float(((gg - rg) == 0).float().mean())}
    print("PC1", json.dumps(pc1), flush=True)
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(tr_dense), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    mk = lambda ix: Loader(Subset(tr, ix.tolist()), bb, dev, a.batch, a.workers)
    t0 = time.time()
    ret, col = TR._mid_train_eval(model, mk(val_idx), dev, distance_mode=str(getattr(args, "dna_distance_mode", "base")),
                                  codebook_size=int(getattr(args, "codebook_size", 32)), map_at_r=resolve_map_at_r(args.dataset), db_loader=mk(opt_idx))
    run = a.run if os.path.exists(os.path.join(a.run, "log.csv")) else os.path.dirname(os.path.dirname(a.run.rstrip("/")))
    rows = {int(r["epoch"]): r for r in csv.DictReader(open(os.path.join(run, "log.csv")))}
    lg = rows[int(ep)] if ep is not None and int(ep) in rows else rows[max(rows)]
    pc2 = {"epoch": ep, "n_val": int(len(val_idx)), "n_db": int(len(opt_idx)), "tool_mAP_at_R": ret.get("mAP_at_R"), "logged_mAP_at_R": float(lg["eval_mAP_at_R"]),
           "tool_unique": col["unique_code_ratio"], "logged_unique": float(lg["eval_unique_code_ratio"]), "seconds": round(time.time() - t0, 1)}
    pc2["abs_diff_mAP_at_R"] = abs(pc2["tool_mAP_at_R"] - pc2["logged_mAP_at_R"]); pc2["abs_diff_unique"] = abs(pc2["tool_unique"] - pc2["logged_unique"])
    ok = (paths_same and labels_same and pc1["max_abs_residual_half"] <= 2e-3 and pc1["max_abs_dense_half"] <= 2e-3 and pc1["max_abs_global"] <= 2e-3
          and pc1["min_row_cos"] > 0.99999 and pc2["abs_diff_mAP_at_R"] < 1e-3 and pc2["abs_diff_unique"] < 2e-3)
    out = {"mode": "pc", "run": a.run, "remote": REMOTE, "dense_cache": args.siglip2_feature_cache_dir, "PC1": pc1, "PC2": pc2, "pass": bool(ok)}
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)); return 0 if ok else 1


def mode_encode(a, dev, bb):
    from torch.utils.data import Subset
    runs = [DTC.load_run(d, dev) for d in a.runs]
    assert len({r[0].dataset for r in runs}) == 1 and len({r[0].dataset_dir for r in runs}) == 1
    q, db = ListDS(runs[0][0], "test"), ListDS(runs[0][0], "database")
    os.environ.setdefault("TQDM_DISABLE", "1")
    names = [os.path.basename(os.path.dirname(os.path.dirname(d.rstrip("/")))) + "__" + os.path.basename(d.rstrip("/")) for d in a.runs]
    for nm in names:
        assert not os.path.exists(os.path.join(a.out_dir, nm)), nm
    rep = {"mode": "encode", "tool": "remote_test_codes", "runs": a.runs, "remote": REMOTE, "limit": a.limit, "splits": {}}
    from dna_utils.runtime_state import resolve_inference_epoch   # read-only re-resolution of what load_run applied (sidecar + args)
    rep["resolved"] = []
    for d, (args_k, model_k, ep_k) in zip(a.runs, runs):
        r0 = resolve_inference_epoch(os.path.join(d, "model_state_dict.pth"), args_k)
        rep["resolved"].append({"endpoint": d, "load_run_epoch": ep_k, "model_current_epoch": int(model_k._current_epoch),
                                "model_sinkhorn_epsilon": model_k._current_sinkhorn_epsilon(), "resolved_epoch": r0.epoch, "source": r0.source,
                                "effective_sinkhorn_epsilon": r0.effective_sinkhorn_epsilon, "sinkhorn_schedule_horizon": r0.sinkhorn_schedule_horizon,
                                "checkpoint_sha256": r0.checkpoint_sha256, "annealing": bool(r0.sinkhorn_annealing_enabled)})
    print("resolved", json.dumps(rep["resolved"]), flush=True)
    for split, ds in (("query", q), ("db", db)):
        base = Subset(ds, list(range(min(a.limit, len(ds))))) if a.limit else ds
        acc = [[] for _ in runs]; t0 = time.time(); n = 0
        for b in Loader(base, bb, dev, a.batch, a.workers):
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
    env = os.path.realpath(sys.prefix) + "/"
    rep["loaded_files"] = sorted({os.path.realpath(f) for f in (getattr(x, "__file__", None) for x in list(sys.modules.values()))
                                  if f and os.path.isfile(f) and not os.path.realpath(f).startswith(env) and not os.path.realpath(f).startswith("/tmp/")})
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "encode_report.json"), "x") as f:
        json.dump(rep, f, indent=1)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pc", "encode"]); ap.add_argument("--run"); ap.add_argument("--runs", nargs="+")
    ap.add_argument("--out"); ap.add_argument("--out_dir"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pc_rows", type=int, default=64); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; bb = DC.load_backbone(dev)
    sys.exit(mode_pc(a, dev, bb) if a.mode == "pc" else mode_encode(a, dev, bb))


if __name__ == "__main__":
    main()
