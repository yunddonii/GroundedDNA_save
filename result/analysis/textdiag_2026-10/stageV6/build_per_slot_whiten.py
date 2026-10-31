"""Per-slot partial-whitening statistics for --text_whiten_per_slot (2026-10-22, centering arm; user decision: per-slot fixed statistics
replace the per-image axis centering). For every local text_part column m (1..4) of a cache: mu_m, U_m, S_m fitted on that column alone over the
optimization-train rows with text (same rows, mean, covariance and eigendecomposition as scripts/build_text_whiten_matrix.py
--local_slots_only, which pools the four columns). Column 0 (the v6 placeholder) gets mu 0, U I, S 1. Writes <out>.npz (mu [5, D], U [5, D, D],
S [5, D]) and <out>.npz.meta.json (leakage_free_fit, rows_used, row_index_npy: the loader's leakage check).
Check (--check_pooled SHARED_NPZ): the same code on the pooled local columns reproduces the cache's shared whitening (mu equal, W = U diag(S^-g) U^T
equal within float tolerance), so the per-slot fit differs from the shared one only in which vectors enter it.
Usage: build_per_slot_whiten.py --cache_dir DIR --out NPZ [--check_pooled SHARED_NPZ]
"""
import argparse, json, os

import numpy as np


def fit(X):
    mu = X.mean(axis=0).astype(np.float32); c = X - mu
    Sig = (c.T @ c) / max(c.shape[0] - 1, 1); Sig = (Sig + Sig.T) * 0.5
    S_asc, U_asc = np.linalg.eigh(Sig.astype(np.float64)); order = np.argsort(-S_asc)
    return mu, U_asc[:, order].astype(np.float32), S_asc[order].astype(np.float32)


def W_of(U, S, g=0.25, eps=1e-5):
    return U @ np.diag((S + eps) ** (-g)) @ U.T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--check_pooled", default=None)
    a = ap.parse_args()
    T = np.load(os.path.join(a.cache_dir, "text_part.f16.npy"), mmap_mode="r"); N, M, D = T.shape
    ht = np.load(os.path.join(a.cache_dir, "has_text.bool.npy")); rows_npy = os.path.join(a.cache_dir, "opt_train_rows.npy")
    keep = np.intersect1d(np.where(ht)[0], np.asarray(np.load(rows_npy)).astype(np.int64).ravel())
    X = np.asarray(T[keep], dtype=np.float32)                                     # [n, M, D]
    out = {"mu": np.zeros((M, D), np.float32), "U": np.tile(np.eye(D, dtype=np.float32), (M, 1, 1)), "S": np.ones((M, D), np.float32)}
    for m in range(1, M):
        out["mu"][m], out["U"][m], out["S"][m] = fit(X[:, m, :])
    rep = {}
    if a.check_pooled:
        mu_p, U_p, S_p = fit(X[:, 1:, :].reshape(-1, D)); ref = np.load(a.check_pooled)
        rep = {"pooled_mu_max_abs_diff": float(np.abs(mu_p - ref["mu"]).max()),
               "pooled_W_max_abs_diff": float(np.abs(W_of(U_p, S_p) - W_of(ref["U"], ref["S"])).max()),
               "pooled_S_max_rel_diff": float((np.abs(S_p - ref["S"]) / np.abs(ref["S"]).clip(1e-12)).max())}
        rep["pooled_reproduces_shared"] = rep["pooled_mu_max_abs_diff"] < 1e-5 and rep["pooled_W_max_abs_diff"] < 1e-3
        if not rep["pooled_reproduces_shared"]:
            raise SystemExit(f"pooled check FAILED: {rep}")
    np.savez(a.out, **out)
    npz = a.out if a.out.endswith(".npz") else a.out + ".npz"
    cross = {f"{i}-{j}": float(np.abs(out["mu"][i] - out["mu"][j]).sum()) for i in range(1, M) for j in range(i + 1, M)}
    meta = {"cache_dir": os.path.abspath(a.cache_dir), "per_slot": True, "slot0": "placeholder: mu 0, U I, S 1",
            "rows_used": int(len(keep)), "row_index_npy": os.path.abspath(rows_npy), "leakage_free_fit": True,
            "fit": "per local column: mean, covariance (n-1), eigh descending; as build_text_whiten_matrix.py", "pooled_check": rep,
            "mu_L1_between_slots": cross, "top1_ratio_per_slot": [float(out["S"][m][0] / out["S"][m].sum()) for m in range(M)],
            "built_by": os.path.abspath(__file__)}
    json.dump(meta, open(npz + ".meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
