"""Collision decomposition (2026-11-01, supervision collision_review_20261101.txt): on the image-only validation DB (opt_train rows, the same split
and dataset call as offline_mideval / the trainer's mid-eval), count distinct
  U_K = 5-codeword tuples, U_R = RAW 15-base DNA, U_B = global-first (BIOG) DNA,
so that N - U_B = (N - U_K) + (U_K - U_R) + (U_R - U_B) (G0: the codon is a function of the codeword, so U_K >= U_R >= U_B).
Per stage: U / N, pair_collision = sum_c n_c (n_c - 1) / (N (N - 1)), singleton image fraction, largest bucket, and the collision rate among pairs that
share no label (dataset labels, evaluation only). Per local slot: hard codewords used, RAW codons used, codewords per codon.
Usage: collision_decomp.py --result_dir RUN_OR_EPOCH_DIR --out OUT.json   (may run under g6c_hq.py score --fit, which patches the quantizer)."""
import argparse, json, os, sys
from collections import Counter

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules first
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import extraction_siglip2 as EX                             # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
from slot_aware_projection import batch_global_first        # noqa: E402
for _m in (MS, DL, TR, EX):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def stage(keys, Y):
    N = len(keys); c = Counter(keys); sizes = np.array(list(c.values()))
    pair = float((sizes * (sizes - 1)).sum()) / (N * (N - 1))
    single = float((sizes == 1).sum()) / N
    # collisions among pairs with no shared label: sum over buckets of (#pairs in the bucket with no shared label) / (#no-shared-label pairs overall)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    unrel_coll = 0
    for idx in groups.values():
        if len(idx) > 1:
            S = (Y[idx].astype(np.float32) @ Y[idx].astype(np.float32).T) > 0
            unrel_coll += int((~S).sum() - (~S).diagonal().sum()) // 2
    Yf = Y.astype(np.float32); share = (Yf @ Yf.T) > 0; del Yf
    n_unrel = int((~share).sum() - (~share).diagonal().sum()) // 2
    return {"U": len(c), "U_over_N": len(c) / N, "pair_collision": pair, "singleton_fraction": single, "largest_bucket": int(sizes.max()),
            "unrelated_pair_collision": unrel_coll / max(1, n_unrel), "unrelated_colliding_pairs": unrel_coll, "unrelated_pairs": n_unrel}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(a.result_dir, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    db = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, opt_idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    ext = EX.encode_split(model, db, "cpu", split_name="collision-db")
    cw = ext["codebook_indices"]; raw = ext["base_indices"]; Y = ext.get("multi_hot_labels")
    assert Y is not None and raw.shape[1] == 15 and cw.shape[1] == 5, (raw.shape, cw.shape)
    bio = batch_global_first(raw.astype(np.int8)).astype(np.int64)
    key = lambda X: [x.tobytes() for x in np.ascontiguousarray(X)]
    K, Rr, Bb = key(cw), key(raw), key(bio)
    out = {"result_dir": a.result_dir, "N": int(len(K)), "K": stage(K, Y), "RAW": stage(Rr, Y), "BIOG": stage(Bb, Y)}
    N = out["N"]; out["decomposition"] = {"N_minus_UK": N - out["K"]["U"], "UK_minus_UR": out["K"]["U"] - out["RAW"]["U"], "UR_minus_UB": out["RAW"]["U"] - out["BIOG"]["U"]}
    cod = raw.reshape(-1, 5, 3); cod = cod[:, :, 0] * 16 + cod[:, :, 1] * 4 + cod[:, :, 2]
    out["slots"] = {m: {"codewords_used": int(len(set(cw[:, m]))), "codons_used": int(len(set(cod[:, m]))),
                        "codewords_per_codon": len(set(cw[:, m])) / max(1, len(set(cod[:, m])))} for m in range(5)}
    out["monotone_UK_UR_UB"] = bool(out["K"]["U"] >= out["RAW"]["U"] >= out["BIOG"]["U"])
    from dna_utils.bio_constraints import is_valid_batch
    out["BIOG_valid_fraction"] = float(is_valid_batch(bio).mean()); out["BIOG_length"] = int(bio.shape[1])
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[collision] N {N} U_K {out['K']['U']} U_R {out['RAW']['U']} U_B {out['BIOG']['U']} monotone {out['monotone_UK_UR_UB']}", flush=True)


if __name__ == "__main__":
    main()
