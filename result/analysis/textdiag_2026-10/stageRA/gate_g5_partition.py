"""Addendum GATE G5 (2026-10-31): does a different 64-cell partition of the same pre-quantisation slot token decode better? P0 trained codeword,
P1 k-means(64) on the token, P2 k-means(64) on ridge-predicted word scores; all fitted on opt_train rows; scored with the decoder's decode_slot.
Usage: gate_g5_partition.py --result_dir E --caption_file C --slot2_field F --out OUT.json"""
import argparse, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(TD, "stagePD"))
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402
from sklearn.cluster import KMeans                           # noqa: E402
from sklearn.linear_model import Ridge                       # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True)
    ap.add_argument("--slot2_field", required=True); ap.add_argument("--slot3_field", default="C_action"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); CWD.AXES[1] = a.slot2_field; CWD.AXES[2] = a.slot3_field; MS, DL, HD = CWD.MS, CWD.DL, CWD.HD
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    ck = os.path.join(a.result_dir, "model_state_dict.pth"); model = MS.SigLIP2SemanticOTModel(args)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy"))); allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None,
                               test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows); image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    captions = {}
    for line in open(a.caption_file):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    F = {}
    for name, rowset in (("train", opt), ("heldout", allr - opt)):
        idx = [i for i in range(len(tr)) if int(rows[i]) in rowset and str(image_ids[int(rows[i])]) in captions]
        Z, CB = [], []
        with torch.no_grad():
            for s0 in range(0, len(idx), 64):
                b = [tr[i] for i in idx[s0:s0 + 64]]
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in b]),
                          cached_visual_global=torch.stack([x["cached_visual_global"] for x in b]), cached_text_part_raw=None, cached_has_text=None)
                z = o.get("semantic_visual_tokens"); z = z if z is not None else o["quantizer_input"]
                Z.append(z.float().cpu().numpy()); CB.append(o["codebook_indices"].long().cpu().numpy())
        F[name] = {"z": np.concatenate(Z), "cb": np.concatenate(CB), "caps": [captions[str(image_ids[int(rows[i])])] for i in idx]}
    vocab = CWD.distinctive_vocab(F["train"]["caps"]); K = int(getattr(args, "codebook_size", 64))
    res = {"result_dir": a.result_dir, "K": K, "axes": {}}
    for m, ax in enumerate(CWD.AXES):
        s = m + 1
        Ytr = CWD.multi_hot(F["train"]["caps"], ax, vocab[ax]); Yte = CWD.multi_hot(F["heldout"]["caps"], ax, vocab[ax])
        sc = StandardScaler().fit(F["train"]["z"][:, s]); Xtr, Xte = sc.transform(F["train"]["z"][:, s]), sc.transform(F["heldout"]["z"][:, s])
        km1 = KMeans(K, n_init=4, random_state=0).fit(Xtr)
        reg = Ridge(alpha=10.0).fit(Xtr, Ytr.astype(np.float32)); Ptr, Pte = reg.predict(Xtr), reg.predict(Xte)
        km2 = KMeans(K, n_init=4, random_state=0).fit(Ptr)
        parts = {"P0_codeword": (F["train"]["cb"][:, s], F["heldout"]["cb"][:, s]), "P1_kmeans_token": (km1.labels_, km1.predict(Xte)),
                 "P2_kmeans_wordscores": (km2.labels_, km2.predict(Pte))}
        r = {}
        for nm, (utr, ute) in parts.items():
            d = HD.decode_slot(np.asarray(utr), Ytr, np.asarray(ute), Yte, K, HD.DEFAULT_ALPHA, HD.DEFAULT_MIN_SUPPORT)
            r[nm] = {"AP": d["concept_mAP"], "coverage": d["coverage"], "cells_used": int(len(set(np.asarray(utr).tolist())))}
        res["axes"][ax] = r
        print(ax, {k: round(v["AP"], 4) for k, v in r.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
