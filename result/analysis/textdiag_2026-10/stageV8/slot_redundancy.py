"""(2026-11-23, stage V8 R7; DESIGN_R7_HARDPOOL_SLOTDEC.md A1.4) redundancy between the four local slots' codeword indices. Read-only,
reported only; low redundancy is not a success criterion (a starved or noisy slot also lowers it) and is read with entropy / usage.
Rows (fixed before any arm value): the image-only deployment forward on
  db  = the opt_train rows (the retrieval DB of collision_decomp.py: same split, loader and order), and
  val = the held-out validation rows of the same carve (small N: a 64 x 64 table from ~500-1,000 rows is biased upward; use AMI).
Per row set: per local slot m = 1..4 the codewords used, entropy H (bits) and H / log2(K); per pair (6): MI (bits),
NMI = MI / mean(H_a, H_b) and AMI (sklearn, arithmetic normalisation, chance-corrected). A constant slot (one codeword) gives NA
(null) for its pairs. Labels are not used in MI / NMI / AMI; the trainer's existing label-stratified carve is kept, so the
common loader reads the training labels to fix the same split. No caption and no test file is read.
Usage: slot_redundancy.py --result_dir RUN_OR_EPOCH_DIR --out OUT.json   (written once)"""
import argparse, json, math, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageRA"))
import numpy as np                                          # noqa: E402

PAIRS = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]


def entropy_bits(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mi_bits(a, b):
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True)
    T = np.zeros((len(ua), len(ub))); np.add.at(T, (ia, ib), 1.0); P = T / T.sum()
    pa, pb = P.sum(1, keepdims=True), P.sum(0, keepdims=True); nz = P > 0
    return float((P[nz] * np.log2(P[nz] / (pa @ pb)[nz])).sum())


def redundancy(cw, K):
    """cw [N, 5] int codeword indices (column 0 = global). Returns the record of one row set."""
    from sklearn.metrics import adjusted_mutual_info_score
    cw = np.asarray(cw); assert cw.ndim == 2 and cw.shape[1] == 5 and cw.shape[0] >= 2, cw.shape
    slots = {}
    for m in (1, 2, 3, 4):
        h = entropy_bits(cw[:, m]); slots[str(m)] = {"used": int(len(np.unique(cw[:, m]))), "entropy_bits": h, "entropy_norm": h / math.log2(K)}
    pairs = {}
    for a, b in PAIRS:
        ha, hb = slots[str(a)]["entropy_bits"], slots[str(b)]["entropy_bits"]
        if slots[str(a)]["used"] < 2 or slots[str(b)]["used"] < 2:                 # a constant slot: NMI / AMI undefined
            pairs[f"{a}-{b}"] = {"mi_bits": 0.0, "nmi": None, "ami": None}; continue
        mi = mi_bits(cw[:, a], cw[:, b])
        pairs[f"{a}-{b}"] = {"mi_bits": mi, "nmi": mi / (0.5 * (ha + hb)), "ami": float(adjusted_mutual_info_score(cw[:, a], cw[:, b], average_method="arithmetic"))}
    ok = [v for v in pairs.values() if v["nmi"] is not None]
    return {"N": int(cw.shape[0]), "slots": slots, "pairs": pairs, "pairs_defined": len(ok),
            "mean_nmi": (sum(v["nmi"] for v in ok) / len(ok)) if ok else None, "mean_ami": (sum(v["ami"] for v in ok) / len(ok)) if ok else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        print("refused: the output exists (written once)"); return 2
    import torch
    import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR, extraction_siglip2 as EX
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    for _m in (MS, DL, TR, EX):
        assert _m.__file__.startswith(WT + "/"), _m.__file__
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(a.result_dir, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    K = int(args.codebook_size); out = {"result_dir": a.result_dir, "K": K, "pairs_order": [f"{x}-{y}" for x, y in PAIRS]}
    for name, idx in (("db", opt_idx), ("val", val_idx)):
        ld = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
        cw = EX.encode_split(model, ld, "cpu", split_name=f"redundancy-{name}")["codebook_indices"]
        assert cw.shape == (len(idx), 5) and int(cw.min()) >= 0 and int(cw.max()) < K, (cw.shape, int(cw.min()), int(cw.max()))
        out[name] = redundancy(cw, K)
        print(f"[redundancy] {name}: N {out[name]['N']} used {[out[name]['slots'][str(m)]['used'] for m in (1, 2, 3, 4)]} mean NMI {out[name]['mean_nmi']} mean AMI {out[name]['mean_ami']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
