"""S2 re-review (2026-10-09, no training): do short "attribute + noun" phrases cluster by NOUN or by ATTRIBUTE in the
frozen CLIP text space the router anchors come from? Phrases = colours x nouns and materials x nouns (bare phrases,
same CLIP text features as the caches: get_text_features, max_length 64). Reported raw and after each dataset's
partial whitening (gamma .25, the model's formula). Usage: clip_color_noun_probe.py --out probe.json
"""
import argparse, itertools, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageS0"))
import dense_clip as DC  # noqa: E402

COLORS = ["black", "white", "red", "blue", "green", "yellow", "brown", "gray", "orange", "pink"]
MATERIALS = ["wooden", "metal", "glass", "plastic", "stone"]
OBJ = ["dog", "cat", "car", "bus", "chair", "cup", "bottle", "balloon", "kite", "umbrella", "bench", "bird", "horse",
       "boat", "truck", "bicycle", "bag", "table", "shirt", "flower"]
SCENE = ["sky", "beach", "building", "road", "mountain", "water", "grass", "rock", "wall", "field"]
WHITEN = "/data/yschoi/groundeddna_cache_v6prov/{}_clip_tokens_foils/text_whiten_optTrain_localOnly.npz"


def whitener(ds, gamma=0.25, eps=1e-5):
    b = np.load(WHITEN.format(ds)); mu = b["mu"].astype(np.float64); U = b["U"].astype(np.float64); S = b["S"].astype(np.float64)
    W = U @ np.diag((S + eps) ** (-gamma)) @ U.T
    return lambda x: (x - mu) @ W


def stats(E, attrs, nouns):
    """E[(a, n)] -> unit vectors. Mean cosines and nearest-neighbour shares."""
    keys = list(itertools.product(attrs, nouns)); X = np.stack([E[k] for k in keys]); X /= np.linalg.norm(X, axis=1, keepdims=True)
    C = X @ X.T; np.fill_diagonal(C, -np.inf)
    sa = np.array([[a1 == a2 for (a2, _) in keys] for (a1, _) in keys]); sn = np.array([[n1 == n2 for (_, n2) in keys] for (_, n1) in keys])
    off = ~np.eye(len(keys), dtype=bool)
    k = len(attrs) - 1                              # as many neighbours as same-noun partners exist
    nn = np.argsort(-C, axis=1)[:, :k]
    share_noun = float(np.mean([sn[i, nn[i]].mean() for i in range(len(keys))]))
    share_attr = float(np.mean([sa[i, nn[i]].mean() for i in range(len(keys))]))
    return {"phrases": len(keys), "neighbours_k": k,
            "cos_same_noun_other_attr": round(float(C[sn & ~sa & off].mean()), 4),
            "cos_same_attr_other_noun": round(float(C[sa & ~sn & off].mean()), 4),
            "cos_other_both": round(float(C[~sa & ~sn & off].mean()), 4),
            "nn_share_same_noun": round(share_noun, 4), "nn_share_same_attr": round(share_attr, 4),
            "chance_same_noun": round((len(attrs) - 1) / (len(keys) - 1), 4), "chance_same_attr": round((len(nouns) - 1) / (len(keys) - 1), 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    bb = DC.load_backbone("cpu")
    phrases = sorted(set([f"{c} {n}" for c in COLORS for n in OBJ + SCENE] + [f"{m} {n}" for m in MATERIALS for n in OBJ + SCENE]
                         + OBJ + SCENE))
    T = DC.text_features(bb, phrases, "cpu").numpy().astype(np.float64)   # unit-norm raw CLIP text features
    raw = {p: T[i] for i, p in enumerate(phrases)}
    res = {"phrases": len(phrases)}
    spaces = {"raw": raw}
    for ds in ("flickr25k", "nuswide", "mscoco"):
        W = whitener(ds); Z = W(T); spaces[f"whitened_{ds}"] = {p: Z[i] for i, p in enumerate(phrases)}
    for sp, E in spaces.items():
        r = {}
        for name, attrs, nouns in (("colour x object", COLORS, OBJ), ("colour x scene", COLORS, SCENE),
                                   ("material x object", MATERIALS, OBJ)):
            Ek = {(a_, n): E[f"{a_} {n}"] for a_ in attrs for n in nouns}
            r[name] = stats(Ek, attrs, nouns)
        un = lambda v: v / np.linalg.norm(v)
        r["cos_bare_noun_vs_colour_noun"] = round(float(np.mean([un(E[n]) @ un(E[f"{c} {n}"]) for c in COLORS for n in OBJ + SCENE])), 4)
        r["cos_bare_noun_vs_other_noun"] = round(float(np.mean([un(E[n1]) @ un(E[n2]) for n1 in OBJ + SCENE for n2 in OBJ + SCENE if n1 != n2])), 4)
        res[sp] = r
    json.dump(res, open(a.out, "w"), indent=1)
    for sp in spaces:
        print(sp, {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("cos_same_noun_other_attr", "cos_same_attr_other_noun", "nn_share_same_noun", "nn_share_same_attr")}) for k, v in res[sp].items()})


if __name__ == "__main__":
    main()
