"""K1' pre-check 1 — phrase-neighbour agreement (no training, CPU; user approval 2026-10-10).

Question: K1' shares text targets between images whose axis phrases are similar. Do similar phrases point to images that
show the same thing? Measured on HELD-OUT validation rows only (train_all_rows - opt_train_rows of the S1 cache, the rows
A3 v2 scores), for three caption sets: old (V5b COCO / V4 NUS, Flickr; the captions of S1b / S1v), S2c (v3), S2n (v3 without
colour words). Phrase space = the CLIP text feature after the run's OWN partial whitening (gamma .25), i.e. the space K1'
would use. For every validation row and axis, its k = 10 nearest phrases among the other validation rows; each neighbour
pair is scored by
  * same head noun (label-free; validate_pilot.head_noun; noun axes only),
  * label Jaccard and any-shared-label (dataset labels: COCO 80 categories, NUS 21 tags, Flickr 24 labels) —
    EVALUATION ONLY (user decision 2026-10-10): reported, never used to set anything,
against random pairs and image neighbours (k = 10 by the cached CLIP image feature `visual_global`).
Soft-sharing temperature (label-free rule, TRAINING rows only): per caption set and axis, the tau at which the image's own
phrase keeps half of the soft-target weight in random batches of 64 (bisection), and the effective number of batch-mates
sharing the other half. Then, on validation rows, the label Jaccard of the soft target's non-self weight against uniform
weight (evaluation only). Writes precheck/phrase_neighbours.json and prints markdown tables.
"""
import json, os, sys
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "stageS2"))
from validate_pilot import head_noun  # noqa: E402

C = "/home/yschoi/gdna_cache_dense"; V = "/data/yschoi/groundeddna_cache_v6prov"; Q = "/data/yschoi/dataset/deephashing/cache"
DS = {"mscoco": ("MSCOCO", f"{Q}/mscoco_qwen3_v5b_trainset.jsonl"), "nuswide": ("NUSWIDE", f"{Q}/nuswide_qwen3_v4_trainset.jsonl"),
      "flickr25k": ("Flickr25k", f"{Q}/flickr25k_qwen3_v4_trainset.jsonl")}
K = 10; RNG = np.random.default_rng(20261010)
SETS = {  # name: (cache suffix, caption file in that cache or None for old, whitening npz, {axis: text_part column})
    "old": ("", None, "{V}/{ds}_clip_tokens_foils/text_whiten_optTrain_localOnly.npz",
            {"primary": 1, "secondary": 2, "activity": 3, "slot4 colour": 4, "scene": 5}),
    "S2c": ("_s2cap", "captions_s2v3.jsonl", "{C}/{ds}_clip_tokens_s1_s2cap/text_whiten_s2cap_optTrain_localOnly.npz",
            {"primary": 1, "secondary": 2, "activity": 3, "scene": 4}),
    "S2n": ("_s2capn", "captions_s2v3nc.jsonl", "{C}/{ds}_clip_tokens_s1_s2capn/text_whiten_s2capn_optTrain_localOnly.npz",
            {"primary": 1, "secondary": 2, "activity": 3, "scene": 4}),
}
FIELD = {"primary": "C_primary_object", "secondary": "C_secondary_object", "activity": "C_activity_or_relation",
         "slot4 colour": "C_color_texture", "scene": "C_scene_type"}
NOUN_AX = {"primary", "secondary", "scene"}


def whiten(npz, X, g=0.25, eps=1e-5):
    z = np.load(npz); W = z["U"] @ np.diag((np.clip(z["S"], 0, None) + eps) ** (-g)) @ z["U"].T
    Y = (X.astype(np.float64) - z["mu"]) @ W
    return Y / np.linalg.norm(Y, axis=1, keepdims=True)


def knn(X, k):
    S = X @ X.T; np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


def pair_scores(I, J, L, heads):
    inter = (L[I] & L[J]).sum(1); uni = (L[I] | L[J]).sum(1)
    jac = np.where(uni > 0, inter / np.maximum(uni, 1), 0.0)
    out = {"label_jaccard": round(float(jac.mean()), 4), "any_shared_label": round(float((inter > 0).mean()), 4)}
    if heads is not None:
        ok = np.array([heads[i] is not None and heads[j] is not None for i, j in zip(I, J)])
        same = np.array([heads[i] == heads[j] for i, j in zip(I, J)])
        out["same_head_noun"] = round(float(same[ok].mean()), 4) if ok.any() else None
    return out


def tau_half(X, n_batches=200, B=64):
    """label-free: tau at which the own phrase keeps half of the soft-target weight (training rows)."""
    batches = [RNG.choice(len(X), B, replace=False) for _ in range(n_batches)]
    sims = [X[b] @ X[b].T for b in batches]
    def self_w(t):
        return float(np.mean([np.mean(np.diag(np.exp((s - s.max(1, keepdims=True)) / t) / np.exp((s - s.max(1, keepdims=True)) / t).sum(1, keepdims=True))) for s in sims]))
    lo, hi = 1e-3, 2.0
    for _ in range(40):
        mid = (lo * hi) ** .5
        lo, hi = (lo, mid) if self_w(mid) < .5 else (mid, hi)
    t = (lo * hi) ** .5
    effs = []
    for s in sims:
        w = np.exp((s - s.max(1, keepdims=True)) / t); w /= w.sum(1, keepdims=True); np.fill_diagonal(w, 0)
        p = w / w.sum(1, keepdims=True).clip(1e-12); ent = -(p * np.log(p.clip(1e-12))).sum(1); effs.append(np.exp(ent).mean())
    return t, float(np.mean(effs))


def soft_quality(X, L, t, n_batches=200, B=64):
    """evaluation only: label Jaccard under the soft target's non-self weights vs uniform non-self weights (validation rows)."""
    ws, us = [], []
    for _ in range(n_batches):
        b = RNG.choice(len(X), min(B, len(X)), replace=False)
        s = X[b] @ X[b].T; w = np.exp((s - s.max(1, keepdims=True)) / t); np.fill_diagonal(w, 0); w /= w.sum(1, keepdims=True)
        Lb = L[b]; inter = Lb @ Lb.T; uni = Lb.sum(1)[:, None] + Lb.sum(1)[None, :] - inter
        jac = np.where(uni > 0, inter / np.maximum(uni, 1), 0.0); np.fill_diagonal(jac, 0)
        ws.append((w * jac).sum(1).mean()); us.append(jac.sum(1).mean() / (len(b) - 1))
    return round(float(np.mean(ws)), 4), round(float(np.mean(us)), 4)


def main():
    from dataloaders import load_dataset
    res = {}
    for ds, (dname, oldcap) in DS.items():
        cache = f"{C}/{ds}_clip_tokens_s1"
        tr, _, _ = load_dataset("dataset", dname, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                load_database=False, load_test=False, return_index=True, qwen_text_cache_path=None, siglip2_feature_cache_dir=cache)
        rows = np.asarray(tr._feat_cache_rows); labels = np.asarray(tr.img_labels).astype(bool)
        opt = set(int(r) for r in np.load(f"{cache}/opt_train_rows.npy")); allr = set(int(r) for r in np.load(f"{cache}/train_all_rows.npy"))
        val_i = np.array([i for i in range(len(tr)) if int(rows[i]) in (allr - opt)])
        trn_i = np.array([i for i in range(len(tr)) if int(rows[i]) in opt])
        ids = json.load(open(f"{cache}/image_ids.json"))
        ht = np.load(f"{cache}/has_text.bool.npy")
        val_i = np.array([i for i in val_i if ht[rows[i]]]); trn_i = np.array([i for i in trn_i if ht[rows[i]]])
        vr, trr = rows[val_i], rows[trn_i]; L = labels[val_i]
        vg = np.load(f"{cache}/visual_global.f16.npy", mmap_mode="r"); G = np.asarray(vg[vr], dtype=np.float64); G /= np.linalg.norm(G, axis=1, keepdims=True)
        r = {"rows_validation": int(len(val_i)), "rows_training_for_tau": int(len(trn_i)), "k": K, "label_dims": int(L.shape[1])}
        nI, nJ = np.repeat(np.arange(len(val_i)), K), knn(G, K).reshape(-1)
        rI = RNG.integers(0, len(val_i), 20000); rJ = RNG.integers(0, len(val_i), 20000); keep = rI != rJ; rI, rJ = rI[keep], rJ[keep]
        for name, (suf, capf, wnpz, cols) in SETS.items():
            tp = np.load(f"{C}/{ds}_clip_tokens_s1{suf}/text_part.f16.npy", mmap_mode="r")
            cap_path = oldcap if capf is None else f"{C}/{ds}_clip_tokens_s1{suf}/{capf}"
            caps = {}
            for line in open(cap_path):
                j = json.loads(line); caps[str(j["image_id"])] = j.get("codebook_texts") or j.get("descriptions") or {}
            r[name] = {}
            for ax, col in cols.items():
                Xv = whiten(wnpz.format(V=V, C=C, ds=ds), np.asarray(tp[vr, col]))
                Xt = whiten(wnpz.format(V=V, C=C, ds=ds), np.asarray(tp[trr, col]))
                heads = [head_noun(str((caps.get(str(ids[rr])) or {}).get(FIELD[ax], "") or "")) for rr in vr] if ax in NOUN_AX else None
                pI, pJ = np.repeat(np.arange(len(val_i)), K), knn(Xv, K).reshape(-1)
                t, eff = tau_half(Xt)
                wq, uq = soft_quality(Xv, L, t)
                r[name][ax] = {"phrase_neighbours": pair_scores(pI, pJ, L, heads), "image_neighbours": pair_scores(nI, nJ, L, heads),
                               "random_pairs": pair_scores(rI, rJ, L, heads), "tau_half_self_weight": round(t, 4),
                               "effective_batchmates_at_tau": round(eff, 2), "soft_target_label_jaccard": wq, "uniform_label_jaccard": uq}
                print(ds, name, ax, json.dumps(r[name][ax]), flush=True)
        res[ds] = r
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "phrase_neighbours.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
