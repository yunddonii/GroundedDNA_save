"""K1' pre-check 1, addendum: a sharper soft-sharing rule (no training, CPU).

The first rule (one softmax over the batch including the image itself, tau set so the own phrase keeps half the weight)
spreads the other half over ~48-60 of 63 batch-mates, so the shared part is close to uniform (phrase_neighbours.json).
Revised rule, still label-free: weight 0.5 stays on the image's own phrase; the other 0.5 is a softmax over the 63
batch-mates' phrase similarities (whitened CLIP text) with tau2 set on TRAINING rows so the effective number of
batch-mates (exp entropy) is about 3 (bisection). Quality on VALIDATION rows, against uniform weight over the batch-mates:
share of weight on batch-mates with the same head noun (label-free; noun axes) and label Jaccard (evaluation only).
Writes precheck/phrase_neighbours_sharp.json."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phrase_neighbours as P  # noqa: E402  (same rows, caption sets, whitening and head-noun rule)

RNG = np.random.default_rng(20261011)


def tau2_for(X, target=3.0, n_batches=200, B=64):
    batches = [RNG.choice(len(X), B, replace=False) for _ in range(n_batches)]
    sims = []
    for b in batches:
        s = X[b] @ X[b].T; np.fill_diagonal(s, -np.inf); sims.append(s)
    def eff(t):
        e = []
        for s in sims:
            w = np.exp((s - s.max(1, keepdims=True)) / t); w /= w.sum(1, keepdims=True)
            e.append(np.exp(-(w * np.log(w.clip(1e-12))).sum(1)).mean())
        return float(np.mean(e))
    lo, hi = 1e-4, 1.0
    for _ in range(40):
        mid = (lo * hi) ** .5
        lo, hi = (mid, hi) if eff(mid) < target else (lo, mid)
    t = (lo * hi) ** .5
    return t, eff(t)


def quality(X, L, heads, t, n_batches=300, B=64):
    wj, uj, wh, uh = [], [], [], []
    for _ in range(n_batches):
        b = RNG.choice(len(X), min(B, len(X)), replace=False)
        s = X[b] @ X[b].T; np.fill_diagonal(s, -np.inf)
        w = np.exp((s - s.max(1, keepdims=True)) / t); w /= w.sum(1, keepdims=True)
        u = np.ones_like(w); np.fill_diagonal(u, 0); u /= u.sum(1, keepdims=True)
        Lb = L[b]; inter = Lb.astype(float) @ Lb.T.astype(float); uni = Lb.sum(1)[:, None] + Lb.sum(1)[None, :] - inter
        jac = np.where(uni > 0, inter / np.maximum(uni, 1), 0.0)
        wj.append((w * jac).sum(1).mean()); uj.append((u * jac).sum(1).mean())
        if heads is not None:
            hb = [heads[i] for i in b]
            same = np.array([[hb[i] is not None and hb[i] == hb[j] for j in range(len(b))] for i in range(len(b))], dtype=float)
            ok = np.array([h is not None for h in hb])
            wh.append((w * same).sum(1)[ok].mean()); uh.append((u * same).sum(1)[ok].mean())
    out = {"label_jaccard_soft": round(float(np.mean(wj)), 4), "label_jaccard_uniform": round(float(np.mean(uj)), 4)}
    if heads is not None:
        out.update({"same_head_weight_soft": round(float(np.mean(wh)), 4), "same_head_weight_uniform": round(float(np.mean(uh)), 4)})
    return out


def main():
    from dataloaders import load_dataset
    res = {}
    for ds, (dname, oldcap) in P.DS.items():
        cache = f"{P.C}/{ds}_clip_tokens_s1"
        tr, _, _ = load_dataset("dataset", dname, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                load_database=False, load_test=False, return_index=True, qwen_text_cache_path=None, siglip2_feature_cache_dir=cache)
        rows = np.asarray(tr._feat_cache_rows); labels = np.asarray(tr.img_labels).astype(bool)
        opt = set(int(r) for r in np.load(f"{cache}/opt_train_rows.npy")); allr = set(int(r) for r in np.load(f"{cache}/train_all_rows.npy"))
        ht = np.load(f"{cache}/has_text.bool.npy")
        val_i = np.array([i for i in range(len(tr)) if int(rows[i]) in (allr - opt) and ht[rows[i]]])
        trn_i = np.array([i for i in range(len(tr)) if int(rows[i]) in opt and ht[rows[i]]])
        vr, trr, L = rows[val_i], rows[trn_i], labels[val_i]
        ids = json.load(open(f"{cache}/image_ids.json"))
        res[ds] = {}
        for name, (suf, capf, wnpz, cols) in P.SETS.items():
            tp = np.load(f"{P.C}/{ds}_clip_tokens_s1{suf}/text_part.f16.npy", mmap_mode="r")
            caps = {}
            for line in open(oldcap if capf is None else f"{P.C}/{ds}_clip_tokens_s1{suf}/{capf}"):
                j = json.loads(line); caps[str(j["image_id"])] = j.get("codebook_texts") or j.get("descriptions") or {}
            res[ds][name] = {}
            for ax, col in cols.items():
                w = wnpz.format(V=P.V, C=P.C, ds=ds)
                Xv, Xt = P.whiten(w, np.asarray(tp[vr, col])), P.whiten(w, np.asarray(tp[trr, col]))
                heads = [P.head_noun(str((caps.get(str(ids[r])) or {}).get(P.FIELD[ax], "") or "")) for r in vr] if ax in P.NOUN_AX else None
                t2, e = tau2_for(Xt)
                q = quality(Xv, L, heads, t2)
                res[ds][name][ax] = {"tau2": round(t2, 4), "effective_batchmates": round(e, 2), **q}
                print(ds, name, ax, json.dumps(res[ds][name][ax]), flush=True)
    json.dump(res, open(os.path.join(HERE, "phrase_neighbours_sharp.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
