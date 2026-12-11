"""(2026-12-03, ROT official stage) copy of stageCPDT/remote_test_codes.py (diff remote_test_codes_vs_cpdt.diff). Changes, nothing else:
  (a) mode_encode records, per endpoint, the readout wiring of the loaded model (args free_router_readout / rank, the built
      FreeAnchorRouter's readout, the free_router.* tensor names and shapes present after the load); load_run's own check (no missing
      non-backbone key, no unexpected key) and FreeAnchorRouter._load_from_state_dict's readout-mismatch error stay the load gate;
  (b) mode_pc adds PC2R when --ro_ref is given: the run's validation query (val) and opt_train gallery rows are encoded through this
      remote path (EX.encode_split), projected with the frozen GF projection, and compared with the stored roscore SR code file of the same
      endpoint (rows, paths, labels, row-identical codes, legacy mAP@R from evaluate_retrieval as sr_codes.py calls it vs the roscore
      sidecar, gallery unique-code ratio, routing mode of every encode forward = free_router); thresholds as PC2 (mAP 1e-3, unique 2e-3);
  (c) TD / output names only. PC1 / PC2, ListDS, Loader and the encode loop are unchanged.
---- original header (stageCPDT/remote_test_codes.py) ----
(2026-11-30) stageT/dense_test_codes.py with ONE change: items come from the setting1 lists (DL.ImgRtvDataset, the class the source-cache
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
    if a.ro_ref:   # (b) PC2R: remote path + GF projection vs the stored roscore SR code file and sidecar of this endpoint
        out["PC2R"] = pc2r(a, args, model, dev, bb, tr, val_idx, opt_idx); out["pass"] = bool(ok and out["PC2R"]["ok"])
        out["wiring"] = wiring(args, model)
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)); return 0 if out["pass"] else 1


def wiring(args, model):
    """(a) readout wiring of a loaded model (no forward)."""
    fr = getattr(model, "free_router", None)
    return {"args_free_router_readout": getattr(args, "free_router_readout", None), "args_free_router_readout_rank": getattr(args, "free_router_readout_rank", None),
            "model_free_router_readout": getattr(model, "free_router_readout", None), "router_readout": getattr(fr, "readout", None),
            "router_rank": getattr(fr, "rank", None), "router_tensors": {k: list(v.shape) for k, v in (fr.state_dict().items() if fr is not None else [])}}


def pc2r(a, args, model, dev, bb, tr, val_idx, opt_idx):
    """(b) val / opt_train rows through this remote path -> GF codes vs the stored roscore SR npz + sidecar (same endpoint)."""
    import hashlib
    from torch.utils.data import Subset
    from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r
    sys.path.insert(0, os.path.join(TD, "stageRA")); from slot_aware_projection import gf_batch_project_to_valid
    ref = np.load(a.ro_ref); side = json.load(open(a.ro_sidecar))
    r = {"ro_ref": a.ro_ref, "ro_sidecar": a.ro_sidecar, "same_rows": bool(np.array_equal(ref["q_rows"], val_idx) and np.array_equal(ref["g_rows"], opt_idx)),
         "sidecar_ckpt_matches": side.get("checkpoint_sha256") == hashlib.sha256(open(os.path.join(a.run, "model_state_dict.pth"), "rb").read()).hexdigest()}
    t0 = time.time(); enc = {}; modes = set()
    hook = model.register_forward_hook(lambda mod, inp, out: modes.add(out.get("routing_mode") if isinstance(out, dict) else None))
    for nm, ix in (("q", val_idx), ("g", opt_idx)):
        acc = []
        for b in Loader(Subset(tr, ix.tolist()), bb, dev, a.batch, a.workers):
            one = type("OneBatch", (), {"dataset": range(b["cached_visual_tokens_raw"].shape[0]), "__iter__": lambda self, b=b: iter([b])})()
            acc.append(EX.encode_split(model, one, dev, split_name="pc2r-" + nm))
        enc[nm] = {k: np.concatenate([x[k] for x in acc]) for k in acc[0]}
        g = gf_batch_project_to_valid(enc[nm]["base_indices"], gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False)
        assert g["n_failed"] == 0 and g["compliance_rate"] == 1.0, g["n_failed"]
        enc[nm]["base_indices"] = g["projected_codes"].astype(np.int64)
        r[nm] = {"rows": int(len(ix)), "paths_equal": [str(p) for p in enc[nm]["image_paths"]] == [str(p) for p in ref[nm + "_paths"]],
                 "labels_equal": bool(np.array_equal(enc[nm]["multi_hot_labels"].astype(np.int64), ref[nm + "_labels"].astype(np.int64))),
                 "rows_code_identical": int((enc[nm]["base_indices"].astype(np.int8) == ref[nm + "_dna"]).all(1).sum())}
    hook.remove(); r["routing_modes_seen"] = sorted(str(x) for x in modes)     # caption-free encode must route with the student
    leg = evaluate_retrieval(enc["q"], enc["g"], distance_mode=str(getattr(args, "dna_distance_mode", "base")), precision_at_k_list=(1, 5, 10, 50, 100),
                             remove_self_match=False, map_at_r=resolve_map_at_r(args.dataset))
    uq = lambda c: len({x.tobytes() for x in np.ascontiguousarray(np.asarray(c).astype(np.int8))}) / len(c)
    r.update({"tool_legacy_mAP_at_R": leg.get("mAP_at_R"), "roscore_legacy_mAP_at_R": side["legacy_mAP_at_R"],
              "tool_unique_gallery": uq(enc["g"]["base_indices"]), "roscore_unique_gallery": uq(ref["g_dna"]), "seconds": round(time.time() - t0, 1)})
    r["abs_diff_mAP_at_R"] = abs(r["tool_legacy_mAP_at_R"] - r["roscore_legacy_mAP_at_R"]); r["abs_diff_unique"] = abs(r["tool_unique_gallery"] - r["roscore_unique_gallery"])
    r["ok"] = bool(r["same_rows"] and r["sidecar_ckpt_matches"] and r["routing_modes_seen"] == ["free_router"] and r["q"]["paths_equal"] and r["g"]["paths_equal"] and r["q"]["labels_equal"] and r["g"]["labels_equal"]
                   and r["abs_diff_mAP_at_R"] < 1e-3 and r["abs_diff_unique"] < 2e-3)
    print("PC2R", json.dumps({k: v for k, v in r.items() if k not in ("q", "g")}), flush=True)
    return r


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
        rep.setdefault("wiring", []).append({"endpoint": d, **wiring(args_k, model_k)})   # (a)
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
    ap.add_argument("--ro_ref"); ap.add_argument("--ro_sidecar")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; bb = DC.load_backbone(dev)
    sys.exit(mode_pc(a, dev, bb) if a.mode == "pc" else mode_encode(a, dev, bb))


if __name__ == "__main__":
    main()
