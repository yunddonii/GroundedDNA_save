"""Stage PD addendum J readout: the codeword -> codon map, measured two ways on one checkpoint.

(1) codeword-only decode (what --lambda_codeword_codon_sinkhorn constrains): each codebook's codewords through its codon head,
    distinct 3-base codons among the K codewords;
(2) per sample (what the code actually emits): the deployed forward over the mid-eval validation rows (same split as the
    trainer's mid-eval), per codebook: codewords used, codons used, H(codon | codeword) in bits, mean distinct codons per used
    codeword (spread from the gated global codeword added to the local codeword), mean distinct codewords per used codon
    (collision), and the share of samples whose codon equals the codeword-only decode of their codeword. Plus unique ratios of
    the codeword tuples and of the codon codes over the validation rows.
Usage: codon_map_readout.py --result_dir RUN --out OUT.json   (CUDA_VISIBLE_DEVICES selects the device)
"""
import argparse, collections, json, math, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, DL, TR, EX):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def cond_entropy_bits(pairs):
    """H(Y | X) in bits from a list of (x, y)."""
    by_x = collections.defaultdict(collections.Counter)
    for x, y in pairs:
        by_x[x][y] += 1
    n = len(pairs); h = 0.0
    for c in by_x.values():
        nx = sum(c.values())
        h += nx / n * -sum(v / nx * math.log2(v / nx) for v in c.values())
    return h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    if getattr(model, "free_router", None) is not None:
        assert not any("free_router" in k for k in res.missing_keys + res.unexpected_keys)
    assert not any(k.startswith(("quantizer.", "codon_heads.")) for k in res.missing_keys), res.missing_keys
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()

    # (1) codeword-only decode
    cb = model.quantizer.get_effective_codebooks().detach()             # [M, K, D]
    act = model.quantizer.get_effective_active_mask().detach().cpu()     # [M, K]
    M, K = int(cb.shape[0]), int(cb.shape[1])
    cw_codon = []
    with torch.no_grad():
        for m in range(M):
            lg = model.codon_heads[m].decode_codeword(cb[m])             # [K, 3, 4]
            cw_codon.append([tuple(r) for r in lg.argmax(-1).cpu().tolist()])
    distinct_cw_only = [len({cw_codon[m][k] for k in range(K) if bool(act[m, k])}) for m in range(M)]

    # (2) per sample over the mid-eval validation rows
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    _, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                          seed=int(getattr(args, "val_split_seed", 42)))
    loader = torch.utils.data.DataLoader(Subset(trainset, val_idx.tolist()), batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, drop_last=False)
    ext = EX.encode_split(model, loader, dev, split_name="val")
    cwi = np.asarray(ext["codebook_indices"]); bases = np.asarray(ext["base_indices"])
    n = int(cwi.shape[0]); L = bases.shape[1] // cwi.shape[1]
    assert cwi.shape[1] == M and L == 3, (cwi.shape, bases.shape, M)
    per = []
    for m in range(M):
        cw = cwi[:, m].tolist(); co = [tuple(r) for r in bases[:, 3 * m:3 * m + 3].tolist()]
        pairs = list(zip(cw, co))
        by_cw = collections.defaultdict(set); by_co = collections.defaultdict(set)
        for x, y in pairs:
            by_cw[x].add(y); by_co[y].add(x)
        per.append({"codewords_used": len(by_cw), "codons_used": len(by_co),
                    "H_codon_given_codeword_bits": cond_entropy_bits(pairs),
                    "H_codeword_given_codon_bits": cond_entropy_bits([(y, x) for x, y in pairs]),
                    "codons_per_used_codeword": float(np.mean([len(v) for v in by_cw.values()])),
                    "codewords_per_used_codon": float(np.mean([len(v) for v in by_co.values()])),
                    "share_codon_equals_codeword_only_decode": float(np.mean([co[i] == cw_codon[m][cw[i]] for i in range(n)]))})
    loc = slice(1, M)
    out = {"result_dir": a.result_dir, "epoch": getattr(resolved, "epoch", None), "split": strat, "n_val": n, "K": K, "M": M,
           "routing": "student" if getattr(model, "free_router", None) is not None else "codebook_mean",
           "global_gate": torch.sigmoid(model.global_gate_logits.detach()).cpu().tolist() if not model.disable_global_gate else None,
           "distinct_codons_codeword_only": distinct_cw_only, "per_codebook": per,
           "unique_codeword_tuples_all": len({tuple(r) for r in cwi.tolist()}) / n,
           "unique_codeword_tuples_local": len({tuple(r) for r in cwi[:, loc].tolist()}) / n,
           "unique_codon_codes_all": len({tuple(r) for r in bases.tolist()}) / n,
           "unique_codon_codes_local": len({tuple(r) for r in bases[:, 3:].tolist()}) / n}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "per_codebook"}))


if __name__ == "__main__":
    main()
