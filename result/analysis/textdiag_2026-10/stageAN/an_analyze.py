"""(2026-12-01, user question 2) Analyse an_dump.py outputs. Separates two explanations of the high pairwise similarity of the
student anchors S: (A) structure of the student (query + attention-pooled value; is the pooled value shared by the 4 slots?) vs
(B) the target: the cosine loss drives S_m toward the image-conditional mean of the teacher anchor T_m; if the part of T_m that the
image predicts is shared across slots, ANY image-only predictor collapses. (B) is tested with image-only predictors of T fitted on
the training rows (ridge from image features; k-nearest-neighbour average of T over images close in CLIP global space) and read on
the validation rows. Descriptive. Usage: an_analyze.py OUT.json IN.npz [IN.npz ...]"""
import json, os, sys
import numpy as np


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def pair_cos(A):                       # A [n, 4, D] -> mean pairwise cos over the 6 slot pairs
    a = nrm(A.astype(np.float64)); G = np.einsum("nmd,nkd->nmk", a, a); iu = np.triu_indices(4, 1)
    return float(G[:, iu[0], iu[1]].mean())


def ridge(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return lambda Z: (Z - mx) @ W + my


def main():
    out = {}
    for p in sys.argv[2:]:
        z = np.load(p); nm = os.path.basename(p)[:-4]; sp = z["split"]; ht = z["has_text"]
        S, T, P = (z[k].astype(np.float64) for k in ("S", "T", "P")); Q = z["Q"].astype(np.float64)
        va, tr = sp == 0, (sp == 1) & ht
        r = {"n_val": int(va.sum()), "n_train_with_text": int(tr.sum())}
        r["pair_cos_S_val"] = pair_cos(S[va]); r["pair_cos_T_val"] = pair_cos(T[va])
        r["pair_cos_pooled_part_val"] = pair_cos(P[va])
        qn = nrm(Q); r["pair_cos_queries"] = float((qn @ qn.T)[np.triu_indices(4, 1)].mean())
        r["norm_query"] = [round(float(x), 3) for x in np.linalg.norm(Q, axis=-1)]
        r["norm_pooled_val"] = [round(float(x), 3) for x in np.linalg.norm(P[va], axis=-1).mean(0)]
        r["attn_eff_patches_val"] = [round(float(x), 1) for x in np.exp(z["ent"][va]).mean(0)]
        # shared component c = mean over the 4 slots; share of the squared norm it explains
        for k, A in (("S", S), ("T", T)):
            c = A[va].mean(1, keepdims=True); r[f"shared_share_{k}"] = float((np.linalg.norm(c, axis=-1) ** 2).mean() / (np.linalg.norm(A[va], axis=-1) ** 2).mean())
        # per-slot dataset means of T (train) and their pairwise cos; share of T explained by its slot mean
        mu = T[tr].mean(0); mun = nrm(mu); r["T_slot_mean_pair_cos"] = float((mun @ mun.T)[np.triu_indices(4, 1)].mean())
        r["T_slot_mean_norm_over_rms"] = [round(float(np.linalg.norm(mu[m]) / np.sqrt((np.linalg.norm(T[tr][:, m], axis=-1) ** 2).mean())), 3) for m in range(4)]
        r["cos_S_T_val_per_slot"] = [round(float((nrm(S[va][:, m]) * nrm(T[va][:, m])).sum(-1).mean()), 3) for m in range(4)]
        # image-only predictors of T (train rows -> val rows)
        X = np.concatenate([z["kmean"], z["vglob"]], 1).astype(np.float64); X = X / np.linalg.norm(X, axis=1, keepdims=True)
        preds = {}
        for lam in (1e-2, 1e0):
            f = [ridge(X[tr], nrm(T[tr][:, m]), lam) for m in range(4)]
            preds[f"ridge_{lam:g}"] = np.stack([f[m](X[va]) for m in range(4)], 1)
        g = nrm(z["vglob"].astype(np.float64)); sim = g[va] @ g[tr].T
        Tn = nrm(T[tr])
        for k in (10, 50):
            nn = np.argpartition(-sim, k, axis=1)[:, :k]
            preds[f"knn_{k}"] = Tn[nn].mean(1)
        for kname, Pd in preds.items():
            r[f"pred_{kname}"] = {"pair_cos": pair_cos(Pd),
                                  "cos_to_T_per_slot": [round(float((nrm(Pd[:, m]) * nrm(T[va][:, m])).sum(-1).mean()), 3) for m in range(4)]}
        out[nm] = r
        print(nm, json.dumps(r, indent=None)[:2000]); print()
    json.dump(out, open(sys.argv[1], "x"), indent=1)


if __name__ == "__main__":
    main()
