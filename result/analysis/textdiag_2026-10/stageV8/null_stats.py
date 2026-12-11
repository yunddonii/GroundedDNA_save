"""(2026-11-19, stage V8 R6; PREREGISTRATION_R6_NULL.md; supervision audit_R6_code_launch items 2-3) deployment routing statistics of a
finished checkpoint: the caption-free (student-routed) forward on the held-out validation rows (same carve as the trainer /
offline_mideval). Scoring-time read like the other scorers; no training forward, no test split.
  arm mode (NUL / NULG checkpoint): plan = out["routing_matrix_with_null"] [B, N, 5] (4 locals + null);
  --baseline (CURRENT checkpoint, no dustbin): plan = out["local_routing_matrix"] [B, N, 4], null = 0.
Per image: total = local mass (+ null mass); null share = null / total; per-axis local share over the total (CURRENT: local4 total;
NUL / NULG: local4 + null total) AND per-axis share renormalised over the four locals only (comparable across arms); near-empty local
axis = share < 1e-3 (not exactly 0). Fail-closed (exit 2, INVALID, nothing written): any non-finite value, a share outside [0, 1], a
wrong shape, a routing mode other than free_router, or a row count different from the carve. Cross-check: the model's own
routing_null_share equals the recomputed one (arm mode).
Usage: null_stats.py [--baseline] --result_dir CKPT_DIR --out OUT.json"""
import argparse, json, os, sys

import numpy as np

EMPTY = 1e-3


class Invalid(ValueError):
    pass


def summarize(local, null, expected_rows):
    """local [R, N, 4] and null [R, N] plan masses (numpy, float64) -> statistics dict; raises Invalid on any inconsistency."""
    local = np.asarray(local, dtype=np.float64); null = np.asarray(null, dtype=np.float64)
    if local.ndim != 3 or local.shape[-1] != 4 or null.shape != local.shape[:2]:
        raise Invalid(f"shapes local {local.shape} null {null.shape}")
    if local.shape[0] != int(expected_rows):
        raise Invalid(f"rows {local.shape[0]} != expected {expected_rows}")
    if not (np.isfinite(local).all() and np.isfinite(null).all()) or (local < 0).any() or (null < 0).any():
        raise Invalid("non-finite or negative plan mass")
    lm = local.sum(axis=1)                                    # [R, 4]
    nm = null.sum(axis=1)                                     # [R]
    tot = lm.sum(-1) + nm
    if (tot <= 0).any():
        raise Invalid("an image with zero total plan mass")
    ns = nm / tot; share = lm / tot[:, None]; share_loc = lm / lm.sum(-1, keepdims=True).clip(1e-300)
    for name, x in (("null share", ns), ("local share", share), ("local-only share", share_loc)):
        if not (np.isfinite(x).all() and (x >= -1e-12).all() and (x <= 1 + 1e-9).all()):
            raise Invalid(f"{name} outside [0, 1] or non-finite")
    near_empty = (share < EMPTY)
    out = {"n_rows": int(local.shape[0]),
           "null_share": {"mean": float(ns.mean()), "median": float(np.median(ns)), "q10": float(np.quantile(ns, .1)),
                          "q90": float(np.quantile(ns, .9)), "max": float(ns.max()), "frac_images_gt_0.01": float((ns > 0.01).mean()),
                          "frac_images_zero": float((ns == 0).mean())},
           "near_empty_local_rate": float(near_empty.mean()), "near_empty_local_rate_per_axis": near_empty.mean(0).tolist(),
           "local_share_of_total_per_axis": share.mean(0).tolist(), "local_share_renormalised_per_axis": share_loc.mean(0).tolist()}
    m = out["null_share"]["mean"]
    out["mechanism"] = ("inactive in this setting (deployment mean null < .01)" if m < 0.01 else
                        "degenerate (mean null > .5 or near-empty local rate > .05)" if (m > 0.5 or out["near_empty_local_rate"] > 0.05)
                        else "active")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", action="store_true", help="CURRENT checkpoint without a dustbin (local plan only)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("refused: written once"); return 2
    WT = "/home/yschoi/gdna_textdiag"
    sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import val_split as VS
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    for _m in (MS, DL, TR, VS):
        assert _m.__file__.startswith(WT + "/"), _m.__file__
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    kappa = getattr(args, "routing_dustbin_kappa", None); kappa = None if kappa in (None, "None") else float(kappa)
    if a.baseline != (kappa is None):
        print(f"INVALID: --baseline {a.baseline} but routing_dustbin_kappa {kappa}"); return 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    if res.unexpected_keys or any("free_router" in k for k in res.missing_keys):
        print(f"INVALID: state dict {res.missing_keys} {res.unexpected_keys}"); return 2
    apply_inference_epoch(model, ckpt, args); model.to(dev).eval()
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                                     test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
                                     return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                     siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    _, val_idx, _ = VS.carve_val_indices(VS.get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, val_idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    L, Nl, own, gw, modes = [], [], [], [], set()
    with torch.no_grad():
        for batch in dl:
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=batch["cached_visual_tokens_raw"].to(dev), cached_visual_global=batch["cached_visual_global"].to(dev),
                      cached_text_part_raw=None, cached_has_text=None)
            modes.add(o["routing_mode"])
            if kappa is None:
                lp = o["local_routing_matrix"]; L.append(lp.double().cpu().numpy()); Nl.append(np.zeros(lp.shape[:2]))
            else:
                p5 = o["routing_matrix_with_null"]
                if p5 is None or p5.shape[-1] != 5:
                    print("INVALID: no 5-column plan"); return 2
                L.append(p5[..., :4].double().cpu().numpy()); Nl.append(p5[..., 4].double().cpu().numpy())
                own.append(o["routing_null_share"].double().cpu().numpy())
                if o.get("routing_null_global_weight") is not None:
                    gw.append(o["routing_null_global_weight"].double().cpu().numpy())
    if modes != {"free_router"}:
        print(f"INVALID: routing modes {modes}"); return 2
    try:
        out = summarize(np.concatenate(L), np.concatenate(Nl), len(val_idx))
        if own:
            ow = np.concatenate(own); rec = out["null_share"]
            if not np.isfinite(ow).all() or abs(float(ow.mean()) - rec["mean"]) > 1e-5:
                raise Invalid(f"model routing_null_share mean {float(ow.mean())} != recomputed {rec['mean']}")
        if gw:
            g = np.concatenate(gw)
            if not (np.isfinite(g).all() and (g >= 0).all() and (g <= 1).all()):
                raise Invalid("null_global_weight non-finite or outside [0, 1]")
            out["null_global_weight_mean"] = float(g.mean())
    except Invalid as e:
        print(f"INVALID: {e}"); return 2
    out.update({"result_dir": a.result_dir, "mode": "baseline (CURRENT, local4 total)" if kappa is None else "arm (local4 + null total)",
                "kappa": kappa, "routing_modes": sorted(modes)})
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out)); return 0


if __name__ == "__main__":
    sys.exit(main())
