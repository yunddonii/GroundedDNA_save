"""Addendum GATE G1 (2026-10-31): linear probes of axis words from deployed pre-quantisation slot tokens (OWN / OTHERS / CONTEXT / CODEWORD),
fitted on opt_train rows, scored on held-out rows with the decoder's per-image AP. Usage: gate_g1_probe.py --result_dir E --caption_file C
--slot2_field F --out OUT.json"""
import argparse, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(TD, "stagePD"))
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402  (worktree modules, vocabulary, multi-hot)
from sklearn.linear_model import Ridge                       # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402


def ap_rows(S, Y):
    aps = []
    for s, y in zip(S, Y):
        if y.sum() == 0:
            continue
        o = np.argsort(-s, kind="stable"); r = y[o]; h = np.flatnonzero(r) + 1.0
        aps.append(float((np.arange(1, len(h) + 1) / h).mean()))
    return float(np.mean(aps)), len(aps)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True)
    ap.add_argument("--slot2_field", required=True); ap.add_argument("--slot3_field", default="C_action"); ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=10.0); a = ap.parse_args()
    CWD.AXES[1] = a.slot2_field; CWD.AXES[2] = a.slot3_field
    MS, DL = CWD.MS, CWD.DL
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth"); model = MS.SigLIP2SemanticOTModel(args)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ckpt, args); model.eval()
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy"))); allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None,
                               test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows); image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    captions = {}
    for line in open(a.caption_file):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    feats = {}
    for name, rowset in (("train", opt), ("heldout", allr - opt)):
        idx = [i for i in range(len(tr)) if int(rows[i]) in rowset and str(image_ids[int(rows[i])]) in captions]
        Z, Q = [], []
        with torch.no_grad():
            for s0 in range(0, len(idx), 64):
                b = [tr[i] for i in idx[s0:s0 + 64]]
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in b]),
                          cached_visual_global=torch.stack([x["cached_visual_global"] for x in b]), cached_text_part_raw=None, cached_has_text=None)
                z = o.get("semantic_visual_tokens"); z = z if z is not None else o["quantizer_input"]
                Z.append(z.float().cpu().numpy()); Q.append(o["quantized_tokens"].float().cpu().numpy())
        feats[name] = {"z": np.concatenate(Z), "q": np.concatenate(Q), "caps": [captions[str(image_ids[int(rows[i])])] for i in idx]}
    vocab = CWD.distinctive_vocab(feats["train"]["caps"])
    res = {"result_dir": a.result_dir, "n_train": len(feats["train"]["caps"]), "n_heldout": len(feats["heldout"]["caps"]), "alpha": a.alpha, "axes": {}}
    for m, ax in enumerate(CWD.AXES):
        Ytr = CWD.multi_hot(feats["train"]["caps"], ax, vocab[ax]); Yte = CWD.multi_hot(feats["heldout"]["caps"], ax, vocab[ax])
        s = m + 1; others = [k for k in range(5) if k != s]
        sets = {"OWN": lambda F: F["z"][:, s], "OTHERS": lambda F: F["z"][:, others].reshape(len(F["z"]), -1),
                "CONTEXT": lambda F: F["z"].reshape(len(F["z"]), -1), "CODEWORD": lambda F: F["q"][:, s]}
        r = {"vocab": len(vocab[ax])}
        for nm, fx in sets.items():
            Xtr, Xte = fx(feats["train"]), fx(feats["heldout"]); sc = StandardScaler().fit(Xtr)
            reg = Ridge(alpha=a.alpha).fit(sc.transform(Xtr), Ytr.astype(np.float32))
            r[nm], r["n_queries"] = ap_rows(reg.predict(sc.transform(Xte)), Yte)
        res["axes"][ax] = r
        print(ax, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
