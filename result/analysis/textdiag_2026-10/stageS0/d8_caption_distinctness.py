"""D8 (a)-(d) — how distinct are the four local axis captions of an image? (Stage S0; rules in PREREGISTRATION.md)

Per dataset (Flickr25K V4, NUS-WIDE V4, MS-COCO V5b; cache text_part[:, 1:5], raw EOS CLIP text features):
 (a) within-image cross-axis cosine (mean of the 6 local pairs), raw and after the model's partial whitening
     (text_whiten_optTrain_localOnly.npz, gamma .25, eps 1e-5: W = U diag((S+eps)^-gamma) U^T, x -> (x - mu) W);
 (b) cross-image same-axis and cross-image cross-axis cosine on 20,000 random row pairs (seed 1234);
 (c) 4-way axis identification by nearest axis centroid (centroids from opt-train rows, scored on held-out rows);
 (d) the existing D2 shared-element rates (d2/*.json, k = 10): own-axis share vs other-axis share vs image neighbours.
Usage: d8_caption_distinctness.py --out d8.json
"""
import argparse, json, os
import numpy as np

CACHE = "/data/yschoi/groundeddna_cache_v6prov/{}_clip_tokens"
WHITEN = "/data/yschoi/groundeddna_cache_v6prov/{}_clip_tokens_foils/text_whiten_optTrain_localOnly.npz"
D2 = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/d2/{}.json"
SETS = [("flickr25k", "flickr25k_v4"), ("nuswide", "nuswide_v4"), ("mscoco", "mscoco_v5b")]
AXES = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture"]


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def whitener(path, gamma=0.25, eps=1e-5):
    b = np.load(path); mu = b["mu"].astype(np.float64); U = b["U"].astype(np.float64); S = b["S"].astype(np.float64)
    W = U @ np.diag((S + eps) ** (-gamma)) @ U.T
    return lambda x: (x - mu) @ W


def stats(T, opt_mask, rng):
    """T [N, 4, D] (any space). Returns (a), (b), (c)."""
    Tn = nrm(T); N = len(Tn)
    within = np.mean([(Tn[:, i] * Tn[:, j]).sum(-1).mean() for i in range(4) for j in range(i + 1, 4)])
    within_pairs = {f"{AXES[i][2:]}~{AXES[j][2:]}": round(float((Tn[:, i] * Tn[:, j]).sum(-1).mean()), 4)
                    for i in range(4) for j in range(i + 1, 4)}
    a = rng.integers(0, N, 20000); b = rng.integers(0, N, 20000); keep = a != b; a, b = a[keep], b[keep]
    same = [float((Tn[a, m] * Tn[b, m]).sum(-1).mean()) for m in range(4)]
    cross = float(np.mean([(Tn[a, m] * Tn[b, k]).sum(-1).mean() for m in range(4) for k in range(4) if m != k]))
    cent = nrm(np.stack([Tn[opt_mask, m].mean(0) for m in range(4)]))         # [4, D]
    held = Tn[~opt_mask]                                                      # [n, 4, D]
    pred = np.argmax(held @ cent.T, axis=-1)                                  # [n, 4]
    acc = float((pred == np.arange(4)[None, :]).mean())
    per_axis_acc = [round(float((pred[:, m] == m).mean()), 4) for m in range(4)]
    return {"within_image_cross_axis_cos": round(float(within), 4), "within_image_pairs": within_pairs,
            "cross_image_same_axis_cos": [round(x, 4) for x in same], "cross_image_same_axis_cos_mean": round(float(np.mean(same)), 4),
            "cross_image_cross_axis_cos": round(cross, 4),
            "axis_identification_acc": round(acc, 4), "axis_identification_acc_per_axis": per_axis_acc, "chance": 0.25}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    res = {}
    for ds, d2name in SETS:
        c = CACHE.format(ds); rng = np.random.default_rng(1234)
        allr = np.asarray(sorted(int(r) for r in np.load(c + "/train_all_rows.npy"))); opt = set(int(r) for r in np.load(c + "/opt_train_rows.npy"))
        has = np.load(c + "/has_text.bool.npy"); allr = allr[has[allr]]
        tp = np.load(c + "/text_part.f16.npy", mmap_mode="r")
        T = np.stack([np.asarray(tp[r][1:5], np.float64) for r in allr])
        opt_mask = np.array([int(r) in opt for r in allr])
        W = whitener(WHITEN.format(ds))
        out = {"rows": int(len(allr)), "held_out_rows": int((~opt_mask).sum()),
               "raw": stats(T, opt_mask, rng), "whitened": stats(W(T.reshape(-1, T.shape[-1])).reshape(T.shape), opt_mask, np.random.default_rng(1234))}
        d2 = json.load(open(D2.format(d2name)))["k"]["10"]
        out["D2_k10"] = {ax: {"own_axis_share": d2[ax]["own_axis_share"], "other_axis_share_mean": d2[ax]["other_axis_share_mean"],
                              "image_nbr_share": d2[ax]["image_nbr_share"], "random_share": d2[ax]["random_share"],
                              "ratio_vs_other": d2[ax]["ratio_vs_other"], "ratio_vs_image": d2[ax]["ratio_vs_image"],
                              "D2_pass": bool(d2[ax]["own_axis_share"] >= .50 and d2[ax]["ratio_vs_other"] >= 1.5 and d2[ax]["ratio_vs_image"] >= 1.25)}
                         for ax in AXES if ax in d2}
        res[ds] = out
        r, w = out["raw"], out["whitened"]
        print(f"{ds}: rows {out['rows']} | within-image cross-axis cos raw {r['within_image_cross_axis_cos']} whitened {w['within_image_cross_axis_cos']} | "
              f"cross-image same-axis raw {r['cross_image_same_axis_cos_mean']} | cross-image cross-axis raw {r['cross_image_cross_axis_cos']} | "
              f"axis id acc raw {r['axis_identification_acc']} whitened {w['axis_identification_acc']}")
        for ax, v in out["D2_k10"].items():
            print(f"   D2 {ax[2:]}: own {v['own_axis_share']} other {v['other_axis_share_mean']} image {v['image_nbr_share']} pass {v['D2_pass']}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
