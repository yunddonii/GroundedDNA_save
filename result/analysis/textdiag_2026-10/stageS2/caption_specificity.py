"""S2 caption measurements added after the cells (read-only; no training):
1. image-identifying detail: CLIP image -> own-caption retrieval (R@1, R@10) among 1,000 random caption-bearing rows (seed 1234),
   per field, old captions (S1 cache: global, primary, secondary, activity, scene) vs S2c (v3) vs S2n (v3 without colour words);
   image = cached `visual_global` (CLIP joint space), caption = cached `text_part` (same encoder for all sets);
2. within-image axis-caption cosine over the four local fields the model reads, raw and after each run's own partial whitening
   (gamma .25, as model_siglip2._whiten), on rows that have captions in both caches.
Writes stageS2/caption_specificity.json."""
import json, os
import numpy as np

C = "/home/yschoi/gdna_cache_dense"; V = "/data/yschoi/groundeddna_cache_v6prov"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "caption_specificity.json")
FIELDS = ["global", "primary", "secondary", "activity", "scene"]


def whiten(z, g=0.25, eps=1e-5):
    return z["mu"].astype(np.float64), z["U"] @ np.diag((np.clip(z["S"], 0, None) + eps) ** (-g)) @ z["U"].T


def cos4(X):
    X = X / np.linalg.norm(X, axis=-1, keepdims=True)
    return float(np.mean([np.mean(np.sum(X[:, i] * X[:, j], -1)) for i in range(4) for j in range(i + 1, 4)]))


res = {}
for ds in ("mscoco", "nuswide", "flickr25k"):
    rng = np.random.default_rng(1234)
    ht = np.load(f"{C}/{ds}_clip_tokens_s1/has_text.bool.npy") & np.load(f"{C}/{ds}_clip_tokens_s1_s2cap/has_text.bool.npy")
    vg = np.load(f"{C}/{ds}_clip_tokens_s1/visual_global.f16.npy").astype(np.float64)
    idx = rng.choice(np.where(ht)[0], 1000, replace=False)
    Vn = vg[idx] / np.linalg.norm(vg[idx], axis=1, keepdims=True)
    tp = {"old": (np.load(f"{C}/{ds}_clip_tokens_s1/text_part.f16.npy"), [0, 1, 2, 3, 5]),
          "S2c": (np.load(f"{C}/{ds}_clip_tokens_s1_s2cap/text_part.f16.npy"), [0, 1, 2, 3, 4]),
          "S2n": (np.load(f"{C}/{ds}_clip_tokens_s1_s2capn/text_part.f16.npy"), [0, 1, 2, 3, 4])}
    r = {"retrieval_rows": 1000, "retrieval": {}, "within_image_cos": {}}
    for name, (TP, cols) in tp.items():
        r["retrieval"][name] = {}
        for f, c in zip(FIELDS, cols):
            T = TP[idx, c].astype(np.float64); T /= np.linalg.norm(T, axis=1, keepdims=True)
            S = Vn @ T.T; rank = (S > np.diag(S)[:, None]).sum(1)
            r["retrieval"][name][f] = {"R@1": round(float(np.mean(rank < 1)), 3), "R@10": round(float(np.mean(rank < 10)), 3)}
    loc = {"old": tp["old"][0][ht][:, 1:5], "S2c": tp["S2c"][0][ht][:, 1:5], "S2n": tp["S2n"][0][ht][:, 1:5]}   # model's local slots 1-4
    wf = {"old": f"{V}/{ds}_clip_tokens_foils/text_whiten_optTrain_localOnly.npz",
          "S2c": f"{C}/{ds}_clip_tokens_s1_s2cap/text_whiten_s2cap_optTrain_localOnly.npz",
          "S2n": f"{C}/{ds}_clip_tokens_s1_s2capn/text_whiten_s2capn_optTrain_localOnly.npz"}
    for name, X in loc.items():
        X = X.astype(np.float64); mu, W = whiten(np.load(wf[name]))
        r["within_image_cos"][name] = {"raw": round(cos4(X), 3), "whitened": round(cos4((X - mu) @ W), 3), "rows": int(ht.sum())}
    res[ds] = r
    print(ds, json.dumps(r["within_image_cos"]), {n: {f: v["R@1"] for f, v in r["retrieval"][n].items()} for n in r["retrieval"]})
json.dump(res, open(OUT, "w"), indent=1)
