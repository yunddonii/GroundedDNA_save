"""(2026-12-01 late, user follow-up to question 2) Hypothesis checks on the STORED an_dump outputs + the fixed checkpoints'
student weights (CPU, read-only; no forward, no training). For each dump:
  H-const : does a dataset-wide constant (same for every image) make the 4 student anchors similar?
            share of the per-slot dataset mean in the anchor energy; pairwise cos after removing it.
  H-unif  : is each slot's pooled value close to the UNIFORM average of the image's patch values (attention barely selective)?
            cos(P_m, W_v * mean_n LN(k_n)) and the norm share of the attention-specific remainder.
  H-input : can a linear map of the student's own input summary (mean LN(key)) predict the teacher better than the student?
            ridge on kmean only (fit on opt_train rows with a caption, read on validation rows).
  H-target: does the student match the image-predictable part of the teacher (50-NN average of teacher anchors) more than the
            teacher itself?
  attention vs similarity: per-image Spearman between effective patches (mean of 4 slots) and the within-image pairwise cos.
Descriptive. Usage: an_followup.py OUT.json IN.npz [IN.npz ...] (ckpt path read from IN.json)"""
import json, os, sys
import numpy as np
import torch


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def pair_cos_rows(A):                  # [n, 4, D] -> [n] mean pairwise cos over 6 slot pairs
    a = nrm(A); G = np.einsum("nmd,nkd->nmk", a, a); iu = np.triu_indices(4, 1)
    return G[:, iu[0], iu[1]].mean(1)


def ridge(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return lambda Z: (Z - mx) @ W + my


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    out = {}
    for p in sys.argv[2:]:
        nm = os.path.basename(p)[:-4]; z = np.load(p)
        ck = json.load(open(p[:-4] + ".json"))["ckpt"]
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        Wv = sd["free_router.w_v"].float().numpy().astype(np.float64)
        sp, ht = z["split"], z["has_text"]; va, tr = sp == 0, (sp == 1) & ht
        S, T, P = (z[k].astype(np.float64) for k in ("S", "T", "P")); km = z["kmean"].astype(np.float64)
        r = {}
        # H-const
        for k, A in (("S", S), ("T", T)):
            mu = A[tr].mean(0)                                                    # [4, D] per-slot dataset mean (train rows)
            e = (np.linalg.norm(A[va], axis=-1) ** 2).mean(0)
            r[f"const_share_{k}"] = [round(float(np.linalg.norm(mu[m]) ** 2 / e[m]), 3) for m in range(4)]
            r[f"pair_cos_{k}"] = round(float(pair_cos_rows(A[va]).mean()), 3)
            r[f"pair_cos_{k}_minus_slot_mean"] = round(float(pair_cos_rows(A[va] - mu[None]).mean()), 3)
            mun = nrm(mu); r[f"slot_mean_pair_cos_{k}"] = round(float((mun @ mun.T)[np.triu_indices(4, 1)].mean()), 3)
            # same slot, different images (random pairs): how constant is a slot across images
            rng = np.random.default_rng(0); i, j = rng.integers(0, va.sum(), (2, 4000)); keep = i != j
            Av = nrm(A[va]); r[f"cross_image_same_slot_cos_{k}"] = [round(float((Av[i[keep], m] * Av[j[keep], m]).sum(-1).mean()), 3) for m in range(4)]
        # H-unif
        Pu = km @ Wv.T                                                            # uniform-attention pooled value [n, D]
        cu = (nrm(P[va]) * nrm(Pu[va])[:, None]).sum(-1)                           # [n, 4]
        r["cos_pooled_to_uniform_pool"] = [round(float(x), 3) for x in cu.mean(0)]
        R = P[va] - Pu[va][:, None]
        r["attn_specific_norm_share"] = [round(float(x), 3) for x in (np.linalg.norm(R, axis=-1) / np.linalg.norm(P[va], axis=-1)).mean(0)]
        r["pair_cos_attn_specific_part"] = round(float(pair_cos_rows(R).mean()), 3)
        # H-input: ridge on the student's own input summary only
        X = nrm(km)
        for lam in (1e-2, 1e0):
            f = [ridge(X[tr], nrm(T[tr][:, m]), lam) for m in range(4)]
            Pd = np.stack([f[m](X[va]) for m in range(4)], 1)
            r[f"ridge_kmean_{lam:g}"] = {"pair_cos": round(float(pair_cos_rows(Pd).mean()), 3),
                                         "cos_to_T": [round(float(x), 3) for x in (nrm(Pd) * nrm(T[va])).sum(-1).mean(0)]}
        r["student_cos_to_T"] = [round(float(x), 3) for x in (nrm(S[va]) * nrm(T[va])).sum(-1).mean(0)]
        # H-target: 50-NN average of teacher anchors in CLIP global space
        g = nrm(z["vglob"].astype(np.float64)); sim = g[va] @ g[tr].T
        nn = np.argpartition(-sim, 50, axis=1)[:, :50]; K = nrm(T[tr])[nn].mean(1)
        r["student_cos_to_knn50_T"] = [round(float(x), 3) for x in (nrm(S[va]) * nrm(K)).sum(-1).mean(0)]
        r["knn50_cos_to_T"] = [round(float(x), 3) for x in (nrm(K) * nrm(T[va])).sum(-1).mean(0)]
        # attention spread vs within-image similarity
        effp = np.exp(z["ent"][va]).mean(1); pcs = pair_cos_rows(S[va])
        r["spearman_effpatches_vs_paircosS"] = round(spearman(effp, pcs), 3)
        q = np.quantile(effp, [0, .25, .5, .75, 1.0]); bins = np.digitize(effp, q[1:-1])
        r["paircosS_by_effpatch_quartile"] = [round(float(pcs[bins == b].mean()), 3) for b in range(4)]
        r["effpatch_quartile_edges"] = [round(float(x), 1) for x in q]
        out[nm] = r; print(nm, json.dumps(r)); print()
    json.dump(out, open(sys.argv[1], "x"), indent=1)


if __name__ == "__main__":
    main()
