"""SR contract v2 section 2: extract validation-query and opt_train-gallery codes of ONE run checkpoint (for later use;
real runs are extracted only after the supervision confirms the execution conditions).

Must run under the BIOG wrapper so the codes are the final global-first DNA, the same endpoint as the existing scorers:
  stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py --result_dir <run>/epoch_ckpt/eXXX --out OUT.npz
Same calls as stagePD/offline_mideval.py: model from args.txt, strict=False load, apply_inference_epoch, load_dataset on the
run's cache, carve_val_indices(get_train_labels(trainset), ratio=args.val_split_ratio, seed=args.val_split_seed), plain view,
extraction_siglip2.encode_split. Also records the legacy evaluate_retrieval mAP@R on the same arrays (V4 cross-check).
npz layout: q_rows / g_rows (train-split indices), q_paths / g_paths, q_dna / g_dna [N, 15] int8 (0..3),
q_slot / g_slot [N, 5, 3] int8 (slot 0 = global), q_labels / g_labels multi-hot; a JSON sidecar OUT.json holds the
legacy metrics, the epoch, the checkpoint sha256, the npz sha256 and the DETECTED wrapper mode.
The wrapper check cannot be disabled (S1, follow-up audit 2026-11-25): the active forward must be the function defined in
stageRA/postbio_score.py (pinned sha256, plus its slot_aware_projection.py), its module global MODE must be exactly
'BIOG', and the function it wraps must be model_siglip2's forward. A same-named function defined elsewhere, or the real
wrapper in PASS / BIO / BIOG_NOGLOBAL mode, is refused.
"""
import argparse
import hashlib
import json
import os
import sys

WT = "/home/yschoi/gdna_textdiag"
TD = os.path.join(WT, "result", "analysis", "textdiag_2026-10")
POSTBIO = os.path.join(TD, "stageRA", "postbio_score.py")
POSTBIO_SHA256 = "8ab862b1f69d7fde5b02b45d2ebe179d5d4cc338d0f1d9efc1f39ac5e0612feb"
PROJECTION = os.path.join(TD, "stageRA", "slot_aware_projection.py")
PROJECTION_SHA256 = "a490b42fdae96bdc01636a17ed42927daf7578802fa52715a192a81d4b1e6e16"
REQUIRED_MODE = "BIOG"


class WrapperError(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_biog_wrapper(fwd, model_file, postbio=POSTBIO, postbio_sha=POSTBIO_SHA256, projection=PROJECTION,
                        projection_sha=PROJECTION_SHA256):
    """Prove the active SigLIP2SemanticOTModel.forward is postbio_score.py's wrapper in mode BIOG. Returns the record
    written to the sidecar. Raises WrapperError otherwise. The function name is NOT evidence (every mode uses _forward)."""
    code = getattr(fwd, "__code__", None)
    g = getattr(fwd, "__globals__", None)
    if code is None or g is None:
        raise WrapperError("the active forward is not a Python function")
    rp = os.path.realpath
    if rp(code.co_filename) != rp(postbio):
        raise WrapperError(f"the active forward is defined in {code.co_filename!r}, not in {postbio!r}")
    if rp(g.get("__file__") or "") != rp(postbio):
        raise WrapperError("the active forward's module globals are not postbio_score.py's")
    mode = g.get("MODE")
    if mode != REQUIRED_MODE:
        raise WrapperError(f"postbio_score.py MODE is {mode!r}, not {REQUIRED_MODE!r}")
    orig = g.get("_orig_forward")
    ocode = getattr(orig, "__code__", None)
    if ocode is None or rp(ocode.co_filename) != rp(model_file):
        raise WrapperError("the wrapped function is not model_siglip2's forward")
    got_sha, got_proj = sha(postbio), sha(projection)
    if got_sha != postbio_sha:
        raise WrapperError(f"postbio_score.py sha256 {got_sha} != pinned {postbio_sha}")
    if got_proj != projection_sha:
        raise WrapperError(f"slot_aware_projection.py sha256 {got_proj} != pinned {projection_sha}")
    return {"mode": mode, "wrapper_file": rp(postbio), "wrapper_sha256": got_sha, "projection_sha256": got_proj,
            "wrapped_forward_file": rp(ocode.co_filename)}


def imported_sources():
    """Every module file this process imported from outside the Python environment (worktree, main tree, stage dirs),
    with its sha256. v4_check.py requires each to be pinned with the same hash (catches lazy imports a static trace
    misses). Files loaded by path without entering sys.modules (dna_utils/args_txt_sign.py) are pinned explicitly."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if rf.startswith(("/home/yschoi/.conda/", "/usr/", "/tmp/")) or not os.path.isfile(rf):
            continue
        out[rf] = sha(rf)
    return dict(sorted(out.items()))


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--result_dir", required=True, help="directory holding args.txt and model_state_dict.pth")
    ap.add_argument("--out", required=True, help="output .npz (a .json sidecar is written next to it)")
    return ap.parse_args()


def main():
    a = parse()
    assert a.out.endswith(".npz"), "--out must end with .npz (np.savez would append it otherwise)"
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    import numpy as np
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import extraction_siglip2 as EX
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    from evaluation_siglip2 import resolve_map_at_r, evaluate_retrieval
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    for m in (MS, DL, TR, EX):
        assert m.__file__.startswith(WT + "/"), m.__file__
    wrapper = verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)     # always on; no CLI escape
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    assert args.hash_target_mode == "siglip_cos"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev
    args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    assert not (set(opt_idx.tolist()) & set(val_idx.tolist())), "query rows in the gallery"
    mk = lambda idx: torch.utils.data.DataLoader(Subset(trainset, idx.tolist()), batch_size=args.batch_size,  # noqa: E731
                                                 shuffle=False, num_workers=0, drop_last=False)
    q = EX.encode_split(model, mk(val_idx), dev, split_name="sr-query")
    g = EX.encode_split(model, mk(opt_idx), dev, split_name="sr-gallery")
    legacy = evaluate_retrieval(q, g, distance_mode=str(getattr(args, "dna_distance_mode", "base")),
                                precision_at_k_list=(1, 5, 10, 50, 100), remove_self_match=False,
                                map_at_r=resolve_map_at_r(args.dataset))
    for e in (q, g):
        assert e["base_indices"].shape[1] == 15 and e["base_indices"].min() >= 0 and e["base_indices"].max() <= 3
        assert "image_paths" in e and "multi_hot_labels" in e, sorted(e)
    np.savez(a.out,
             q_rows=val_idx.astype(np.int64), g_rows=opt_idx.astype(np.int64),
             q_paths=q["image_paths"], g_paths=g["image_paths"],
             q_dna=q["base_indices"].astype(np.int8), g_dna=g["base_indices"].astype(np.int8),
             q_slot=q["base_indices"].reshape(-1, 5, 3).astype(np.int8),
             g_slot=g["base_indices"].reshape(-1, 5, 3).astype(np.int8),
             q_labels=q["multi_hot_labels"].astype(np.int8), g_labels=g["multi_hot_labels"].astype(np.int8))
    side = {"result_dir": a.result_dir, "checkpoint_sha256": sha(ckpt), "epoch": getattr(resolved, "epoch", None),
            "dataset": args.dataset, "split": strat, "n_query": int(len(val_idx)), "n_gallery": int(len(opt_idx)),
            "legacy_mAP_at_R": legacy.get("mAP_at_R"), "legacy_mAP": legacy["mAP"],
            "legacy_R": legacy.get("mAP_R_cutoff"), "npz_sha256": sha(a.out), "device": dev,
            "sr_codes_sha256": sha(os.path.abspath(__file__)), "wrapper": wrapper,
            "imported_sources": imported_sources()}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    print(json.dumps(side))


if __name__ == "__main__":
    main()
