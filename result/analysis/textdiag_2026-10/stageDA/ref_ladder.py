"""Stage DA (2026-11-24): training-free reference ladder for the decoding AP (PRENOTE_REF_LADDER.md). No model forward, CPU only.
Usage: ref_ladder.py --result_dir CURRENT_EPOCH_DIR --caption_file C --slot2_field F --stored STORED_CURRENT_DECODING_JSON --out OUT.json"""
import argparse, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402
from gate_g1_probe import ap_rows                            # noqa: E402
from sklearn.cluster import KMeans                           # noqa: E402
from sklearn.linear_model import Ridge                       # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402

K = 64


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True)
    ap.add_argument("--slot2_field", required=True); ap.add_argument("--slot3_field", default="C_action")
    ap.add_argument("--stored", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); CWD.AXES[1] = a.slot2_field; CWD.AXES[2] = a.slot3_field; DL, HD = CWD.DL, CWD.HD
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); cache = args.siglip2_feature_cache_dir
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
        G = np.stack([tr[i]["cached_visual_global"].float().numpy() for i in idx])
        F[name] = {"g": G, "caps": [captions[str(image_ids[int(rows[i])])] for i in idx]}
    vocab = CWD.distinctive_vocab(F["train"]["caps"])
    st = json.load(open(a.stored))
    par = {"n_train": (len(F["train"]["caps"]), st["n_train"]), "n_heldout": (len(F["heldout"]["caps"]), st["n_heldout"]),
           "vocab_sizes": ({ax: len(vocab[ax]) for ax in CWD.AXES}, st["vocab_sizes"]), "axes": (list(CWD.AXES), st["axes"]),
           "vocab_head": ({ax: vocab[ax][:15] for ax in CWD.AXES}, st["vocab_head"])}
    bad = [k for k, (x, y) in par.items() if x != y]
    assert not bad, f"parity with the stored CURRENT decoding file failed: {bad}"
    res = {"result_dir": a.result_dir, "stored": a.stored, "K": K, "n_train": par["n_train"][0], "n_heldout": par["n_heldout"][0], "parity": "ok", "axes": {}}
    gn = {k: F[k]["g"] / np.linalg.norm(F[k]["g"], axis=1, keepdims=True).clip(1e-12) for k in F}
    kc = KMeans(K, n_init=4, random_state=0).fit(gn["train"]); uc = (kc.labels_, kc.predict(gn["heldout"]))
    rng = np.random.RandomState(0); ur = (rng.randint(0, K, len(gn["train"])), rng.randint(0, K, len(gn["heldout"])))
    sc = StandardScaler().fit(F["train"]["g"]); Xtr, Xte = sc.transform(F["train"]["g"]), sc.transform(F["heldout"]["g"])
    for ax in CWD.AXES:
        Ytr = CWD.multi_hot(F["train"]["caps"], ax, vocab[ax]); Yte = CWD.multi_hot(F["heldout"]["caps"], ax, vocab[ax])
        reg = Ridge(alpha=10.0).fit(Xtr, Ytr.astype(np.float32)); Ptr, Pte = reg.predict(Xtr), reg.predict(Xte)
        ks = KMeans(K, n_init=4, random_state=0).fit(Ptr)
        ko = KMeans(K, n_init=4, random_state=0).fit(Ytr.astype(np.float32))
        parts = {"R0_prior": (np.zeros(len(Ytr), dtype=np.int64), np.zeros(len(Yte), dtype=np.int64)), "Rr_random": ur, "Rc_clip_kmeans": uc,
                 "Rs_clip_semantic": (ks.labels_, ks.predict(Pte)), "Ro_label_oracle": (ko.labels_, ko.predict(Yte.astype(np.float32)))}
        r = {"vocab": len(vocab[ax]), "valid_query_share": float((Yte.sum(1) > 0).mean()), "words_per_valid_image": float(Yte.sum(1)[Yte.sum(1) > 0].mean())}
        for nm, (utr, ute) in parts.items():
            d = HD.decode_slot(np.asarray(utr), Ytr, np.asarray(ute), Yte, K, HD.DEFAULT_ALPHA, HD.DEFAULT_MIN_SUPPORT)
            r[nm] = {"AP": d["concept_mAP"], "coverage": d["coverage"], "cells_used": int(len(set(np.asarray(utr).tolist()))), "n_valid": d["n_valid_queries"]}
        r["Rp_clip_probe"] = {"AP": ap_rows(Pte, Yte)[0]}
        res["axes"][ax] = r
        print(ax, {k: round(v["AP"], 4) for k, v in r.items() if isinstance(v, dict)}, "valid", round(r["valid_query_share"], 3), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
