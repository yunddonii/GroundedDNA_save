"""Offline replay of the trainer's P0 mid-eval on a finished run's FINAL checkpoint (Stage PD amendment 2).

The PD cells' in-training mid-evals were skipped (the extraction guard did not yet accept routing_mode 'free_router'), so
their log.csv has no eval_* values. This script calls the SAME function the trainer calls (train_siglip2._mid_train_eval:
extraction_siglip2.encode_split + evaluation_siglip2.evaluate_retrieval / evaluate_code_collapse) on the SAME split
(val_split.carve_val_indices(get_train_labels(trainset), ratio=args.val_split_ratio, seed=args.val_split_seed)), with the
same dataset call, map@R cut-off, distance mode and codebook size, after setting the model epoch from the checkpoint
(apply_inference_epoch). Positive control: on a base run it must reproduce the logged final-row eval_* values.
Usage: offline_mideval.py --result_dir RUN --out OUT.json   (CUDA_VISIBLE_DEVICES selects the device)
"""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST (slot_role_probe prepends the main tree)
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, DL, TR, EX):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    if res.missing_keys or res.unexpected_keys:
        print("missing", res.missing_keys, "unexpected", res.unexpected_keys)
    if getattr(model, "free_router", None) is not None:      # student routing: the student must load
        assert not any("free_router" in k for k in res.missing_keys + res.unexpected_keys)
    else:                                                    # codebook-mean routing on a checkpoint that may hold a student (ignored)
        assert not any("free_router" in k for k in res.missing_keys)
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    mk = lambda idx: torch.utils.data.DataLoader(Subset(trainset, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                                                 num_workers=0, drop_last=False)
    from evaluation_siglip2 import resolve_map_at_r
    retrieval, collapse = TR._mid_train_eval(
        model, mk(val_idx), dev, distance_mode=str(getattr(args, "dna_distance_mode", "base")),
        codebook_size=int(getattr(args, "codebook_size", 32)), map_at_r=resolve_map_at_r(args.dataset), db_loader=mk(opt_idx))
    out = {"result_dir": a.result_dir, "device": dev, "epoch": getattr(resolved, "epoch", None), "split": strat,
           "n_val": int(len(val_idx)), "n_db": int(len(opt_idx)),
           "eval_mAP": retrieval["mAP"], "eval_mAP_at_R": retrieval.get("mAP_at_R"), "eval_mAP_R_cutoff": retrieval.get("mAP_R_cutoff"),
           "eval_dead_code_ratio_mean": float(np.mean(collapse["dead_code_ratio"])), "eval_unique_code_ratio": collapse["unique_code_ratio"],
           "routing_mode_seen": "see extraction guard"}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__":
    main()
