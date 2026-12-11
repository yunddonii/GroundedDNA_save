"""(2026-11-19, stage V8 R6; PREREGISTRATION_R6_NULL.md / DESIGN_R6_NULL_GLOBAL.md C3) deployment null statistics of a finished NUL / NULG
checkpoint: the caption-free (student-routed) forward on the held-out validation rows (same carve as the trainer / offline_mideval),
reading the model's own outputs routing_null_share, routing_null_eligible_frac, routing_empty_local_frac, routing_local_mass_share
(and routing_null_global_weight for NULG). Scoring-time read like the other scorers; no training forward, no test split.
Usage: null_stats.py --result_dir RUN_OR_EPOCH_CKPT_DIR --out OUT.json   (CUDA_VISIBLE_DEVICES selects the device)"""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import val_split as VS                                      # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
for _m in (MS, DL, TR, VS):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); assert not os.path.exists(a.out), "written once"
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    assert getattr(args, "routing_dustbin_kappa", None) not in (None, "None"), "not a dustbin run"
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert not res.unexpected_keys and not any("free_router" in k for k in res.missing_keys), (res.missing_keys, res.unexpected_keys)
    apply_inference_epoch(model, ckpt, args); model.to(dev).eval()
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                                     test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
                                     return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                     siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    _, val_idx, _ = VS.carve_val_indices(VS.get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, val_idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    keys = ("routing_null_share", "routing_null_eligible_frac", "routing_empty_local_frac", "routing_local_mass_share", "routing_null_global_weight")
    acc = {k: [] for k in keys}; modes = set()
    with torch.no_grad():
        for batch in dl:
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=batch["cached_visual_tokens_raw"].to(dev), cached_visual_global=batch["cached_visual_global"].to(dev),
                      cached_text_part_raw=None, cached_has_text=None)
            modes.add(o["routing_mode"])
            for k in keys:
                if o.get(k) is not None:
                    acc[k].append(o[k].detach().float().cpu().numpy())
    assert modes == {"free_router"}, modes
    ns = np.concatenate(acc["routing_null_share"])
    out = {"result_dir": a.result_dir, "n_rows": int(len(ns)), "routing_modes": sorted(modes), "kappa": float(args.routing_dustbin_kappa),
           "null_share": {"mean": float(ns.mean()), "median": float(np.median(ns)), "q10": float(np.quantile(ns, .1)), "q90": float(np.quantile(ns, .9)),
                          "max": float(ns.max()), "frac_images_gt_0.01": float((ns > 0.01).mean()), "frac_images_zero": float((ns == 0).mean())},
           "eligible_frac_mean": float(np.concatenate(acc["routing_null_eligible_frac"]).mean()),
           "empty_local_rate": float(np.concatenate(acc["routing_empty_local_frac"]).mean()),
           "local_mass_share_mean_per_axis": np.concatenate(acc["routing_local_mass_share"]).mean(0).tolist()}
    if acc["routing_null_global_weight"]:
        out["null_global_weight_mean"] = float(np.concatenate(acc["routing_null_global_weight"]).mean())
    m = out["null_share"]["mean"]
    out["mechanism"] = ("inactive in this setting (deployment mean null < .01)" if m < 0.01 else
                        "degenerate (mean null > .5 or empty-local rate > .05)" if (m > 0.5 or out["empty_local_rate"] > 0.05) else "active")
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__":
    main()
