"""(2026-12-02, user question 3: "slot별 W_v 대신 W_c에서 multi-head(4 head)로 계산") CPU probe on the stored stageAN dumps (fixed
CURRENT checkpoints; no model, no training of the model). Input = the student's own pooled value p_m = sum_n a_mn W_v LN(k_n)
(current attention kept); target = the caption (teacher) anchor T_m, unit-normalised. Linear readouts fitted by ridge on the
opt_train rows with a caption, read on the validation rows:
  shared   : one map A for all 4 slots + per-slot bias (like the current shared W_v + query offset)
  perslot  : one full-rank map A_m per slot (+ bias)                     (per-slot W_v, 4 x D x D)
  head192  : per-slot reduced-rank map of rank D/4 = 192 (+ bias)       (4 heads of one W_c split by slot, each read back to D)
Reading = pairwise cos of the 4 predicted anchors and cos to the teacher (validation). Fixed before running: lambda = 1e-2 x mean
eigenvalue of the centred input covariance; rank 192. This is a probe of a readout on FIXED attention, not a trained model; a trained
model would also change the attention and W_k. Usage: an_readout_probe.py OUT.json IN.npz [IN.npz ...]"""
import json, os, sys
import numpy as np


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def pair_cos(A):
    a = nrm(A); G = np.einsum("nmd,nkd->nmk", a, a); iu = np.triu_indices(A.shape[1], 1)
    return float(G[:, iu[0], iu[1]].mean())


def ridge(X, Y):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    C = Xc.T @ Xc; lam = 1e-2 * np.trace(C) / C.shape[0]
    B = np.linalg.solve(C + lam * np.eye(C.shape[0]), Xc.T @ Yc)
    return B, mx, my, Xc


def main():
    out = {}
    for p in sys.argv[2:]:
        z = np.load(p); nm = os.path.basename(p)[:-4]; sp = z["split"]; ht = z["has_text"].astype(bool)
        P = z["P"].astype(np.float64); T = nrm(z["T"].astype(np.float64)); S = z["S"].astype(np.float64)
        va, tr = sp == 0, (sp == 1) & ht; L = P.shape[1]; r = {}
        # shared: stack slots, one map, per-slot bias via slot one-hot appended
        oh = np.eye(L)[None].repeat(len(P), 0) * 10.0
        Xs = np.concatenate([P, oh], -1)
        B, mx, my, _ = ridge(Xs[tr].reshape(-1, Xs.shape[-1]), T[tr].reshape(-1, T.shape[-1]))
        pred = {"shared": ((Xs[va] - mx) @ B + my)}
        per, rr = [], []
        for m in range(L):
            Bm, mxm, mym, Xc = ridge(P[tr][:, m], T[tr][:, m])
            per.append((P[va][:, m] - mxm) @ Bm + mym)
            Yh = Xc @ Bm; _, _, Vt = np.linalg.svd(Yh, full_matrices=False); V = Vt[:192].T       # reduced-rank ridge (rank 192)
            rr.append((P[va][:, m] - mxm) @ (Bm @ V @ V.T) + mym)
        pred["perslot"] = np.stack(per, 1); pred["head192"] = np.stack(rr, 1)
        r["student_S"] = {"pair_cos": pair_cos(S[va]), "cos_to_T": float((nrm(S[va]) * T[va]).sum(-1).mean())}
        r["teacher_T"] = {"pair_cos": pair_cos(T[va])}
        for k, Y in pred.items():
            r[k] = {"pair_cos": pair_cos(Y), "cos_to_T": float((nrm(Y) * T[va]).sum(-1).mean()),
                    "cos_to_T_per_slot": [round(float((nrm(Y[:, m]) * T[va][:, m]).sum(-1).mean()), 3) for m in range(L)]}
        out[nm] = r; print(nm, json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in r.items()}))
    json.dump(out, open(sys.argv[1], "x"), indent=1)


if __name__ == "__main__":
    main()
