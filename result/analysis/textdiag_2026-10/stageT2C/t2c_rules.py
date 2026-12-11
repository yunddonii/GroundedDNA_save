"""T2C rules (PREREGISTRATION_T2C.md section 2). Pure numpy / torch helpers shared by t2c_extract.py, t2c_score.py and the tests.
No model, no data. Local slots 1-4 only; slot 0 (global) is never touched here.
"""
import numpy as np

RULES = ("K1", "W", "E", "R0", "R1", "R2")
RANDOM_RULES = ("R0", "R1", "R2")
DRAWS = 3
DSID = {"coco": 1, "nus": 2, "flickr": 3}
BASEID = {"CURRENT": 1, "CPD": 2}
SIDE = {"q": 0, "g": 1}
W1_BIN_EDGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


class RuleError(RuntimeError):
    pass


def top2_batch(dsq):
    """dsq [N, K] squared L2 distances, +inf on inactive codewords -> (k1, k2, d1, d2): the two nearest ACTIVE codewords (stable
    order, ties by index) and their Euclidean distances sqrt(max(dsq, 0)). Refuses a row with fewer than two finite entries."""
    d = np.asarray(dsq, dtype=np.float64)
    if d.ndim != 2:
        raise RuleError(f"dsq must be [N, K], got {d.shape}")
    fin = np.isfinite(d)
    if (fin.sum(1) < 2).any():
        raise RuleError("a row has fewer than two active codewords")
    order = np.argsort(np.where(fin, d, np.inf), axis=1, kind="stable")
    k1, k2 = order[:, 0], order[:, 1]
    r = np.arange(d.shape[0])
    d1 = np.sqrt(np.maximum(d[r, k1], 0.0))
    d2 = np.sqrt(np.maximum(d[r, k2], 0.0))
    return k1.astype(np.int64), k2.astype(np.int64), d1, d2


def weights_W(d1, d2):
    """Rule W: w1 = d2 / (d1 + d2), w2 = 1 - w1; w1 = 1 when d1 + d2 == 0."""
    d1 = np.asarray(d1, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)
    s = d1 + d2
    w1 = np.where(s > 0, d2 / np.where(s > 0, s, 1.0), 1.0)
    return w1, 1.0 - w1


def weights_E(n):
    """Rule E (supplementary 'sum', normalised): w1 = w2 = .5."""
    w = np.full(int(n), 0.5, dtype=np.float64)
    return w, 1.0 - w


def random_k(active_row, k1, ds, base, side, draw, row, m):
    """Rule R: one uniform ACTIVE codeword != k1. RNG = default_rng([DSID, BASEID, SIDE, draw, row, m]); labels are never read."""
    act = np.where(np.asarray(active_row, dtype=bool))[0]
    pool = act[act != int(k1)]
    if pool.size == 0:
        raise RuleError("no active codeword other than k1")
    rng = np.random.default_rng([DSID[ds], BASEID[base], SIDE[side], int(draw), int(row), int(m)])
    return int(rng.choice(pool))


def hamming3(a, b):
    """Row-wise Hamming distance between [N, 3] codons."""
    return (np.asarray(a) != np.asarray(b)).sum(-1)


def between(mix, c1, c2):
    """Row-wise: d_H(mix, c1) + d_H(mix, c2) == d_H(c1, c2) (the mixed codon lies on a shortest path between the two codons)."""
    return hamming3(mix, c1) + hamming3(mix, c2) == hamming3(c1, c2)


def w1_bin(w1):
    """Index of the W1_BIN_EDGES interval [e_i, e_{i+1}) (last bin closed at 1.0)."""
    w = np.asarray(w1, dtype=np.float64)
    if (w < W1_BIN_EDGES[0] - 1e-12).any() or (w > 1.0 + 1e-12).any():
        raise RuleError("w1 outside [.5, 1]")
    return np.clip(np.searchsorted(np.asarray(W1_BIN_EDGES[1:-1]), w, side="right"), 0, len(W1_BIN_EDGES) - 2)


def batch_rules(heads, C, active, z, st, idx, dist, hooked_raw, rows, ds, base, side):
    """One forward batch -> raw 15-nt codes for every rule plus readouts and gate values.
    heads: 5 codon heads (callable(x, residual=None, gamma=0.0, text_chunks=None) -> {"logits", "base_indices"}); C [5, K, D] effective
    codebooks; active [5, K] bool; z / st [B, 5, D] (quantizer input / STE tokens); idx [B, 5]; dist [B, 5, K] squared L2;
    hooked_raw [B, 5, 3] the raw codons the heads produced in the real forward; rows [B] train-split row ids (RNG only).
    Codons always come from the real (float32) heads. The linearity check (pre-registration section 6) is measured on a float64 deep copy
    of each head with float64 inputs, so float32 rounding of three separate matmuls cannot mask or fake the affine property; the
    float32 discrepancy is reported separately (not gated)."""
    import copy
    import torch
    B = z.shape[0]
    raw = {r: np.zeros((B, 15), dtype=np.int8) for r in RULES}
    g0 = hooked_raw[:, 0].cpu().numpy().astype(np.int8)
    for r in RULES:
        raw[r][:, :3] = g0
    info = {"k1": np.zeros((B, 4), np.int64), "k2": np.zeros((B, 4), np.int64), "w1": np.zeros((B, 4), np.float64),
            "kr": np.zeros((B, 4, DRAWS), np.int64), "c1": np.zeros((B, 4, 3), np.int8), "c2": np.zeros((B, 4, 3), np.int8)}
    gates = {"k1_equals_assigned_index": True, "k1_raw_equals_hooked_raw": True, "ste_k1_equals_recorded_st": True}
    lin_max = 0.0
    lin32_max = 0.0
    rows = np.asarray(rows, dtype=np.int64)
    for m in range(1, 5):
        h64 = copy.deepcopy(heads[m]).double()
        dsq = dist[:, m, :].double().cpu().numpy()
        k1, k2, d1, d2 = top2_batch(dsq)
        gates["k1_equals_assigned_index"] &= bool(np.array_equal(k1, idx[:, m].cpu().numpy()))
        act = active[m].cpu().numpy().astype(bool)
        if not (act[k1].all() and act[k2].all()):
            raise RuleError("an inactive codeword was selected")
        zm = z[:, m, :]
        C1, C2 = C[m][torch.as_tensor(k1)], C[m][torch.as_tensor(k2)]
        x1 = zm + (C1 - zm)
        x2 = zm + (C2 - zm)
        gates["ste_k1_equals_recorded_st"] &= bool(torch.equal(x1, st[:, m, :]))
        o1 = heads[m](x1, residual=None, gamma=0.0, text_chunks=None)
        o2 = heads[m](x2, residual=None, gamma=0.0, text_chunks=None)
        b1 = o1["base_indices"].to(torch.int64)
        gates["k1_raw_equals_hooked_raw"] &= bool(torch.equal(b1, hooked_raw[:, m].to(torch.int64)))
        raw["K1"][:, 3 * m:3 * m + 3] = b1.cpu().numpy().astype(np.int8)
        info["k1"][:, m - 1], info["k2"][:, m - 1] = k1, k2
        info["c1"][:, m - 1] = b1.cpu().numpy().astype(np.int8)
        info["c2"][:, m - 1] = o2["base_indices"].to(torch.int64).cpu().numpy().astype(np.int8)

        def mixed(w1np, Cb, lb):
            w1t = torch.as_tensor(w1np, dtype=zm.dtype).view(-1, 1)
            x = zm + ((w1t * C1 + (1.0 - w1t) * Cb) - zm)
            o = heads[m](x, residual=None, gamma=0.0, text_chunks=None)
            lin32 = (o["logits"] - (w1t.view(-1, 1, 1) * o1["logits"] + (1.0 - w1t).view(-1, 1, 1) * lb)).abs().max()
            w1d = torch.as_tensor(w1np, dtype=torch.float64).view(-1, 1)
            zd, C1d, Cbd = zm.double(), C1.double(), Cb.double()
            ld = h64(zd + ((w1d * C1d + (1.0 - w1d) * Cbd) - zd))["logits"]
            l1d = h64(zd + (C1d - zd))["logits"]
            lbd = h64(zd + (Cbd - zd))["logits"]
            lin = (ld - (w1d.view(-1, 1, 1) * l1d + (1.0 - w1d).view(-1, 1, 1) * lbd)).abs().max()
            return o["base_indices"].to(torch.int64).cpu().numpy().astype(np.int8), float(lin), float(lin32)

        w1, _ = weights_W(d1, d2)
        info["w1"][:, m - 1] = w1
        raw["W"][:, 3 * m:3 * m + 3], lw, lw32 = mixed(w1, C2, o2["logits"])
        we, _ = weights_E(B)
        raw["E"][:, 3 * m:3 * m + 3], le, le32 = mixed(we, C2, o2["logits"])
        lin_max = max(lin_max, lw, le)
        lin32_max = max(lin32_max, lw32, le32)
        for d, r in enumerate(RANDOM_RULES):
            kr = np.asarray([random_k(act, k1[i], ds, base, side, d, rows[i], m) for i in range(B)], dtype=np.int64)
            dr = np.sqrt(np.maximum(dsq[np.arange(B), kr], 0.0))
            wr, _ = weights_W(d1, dr)
            Cr = C[m][torch.as_tensor(kr)]
            xr = zm + (Cr - zm)
            orr = heads[m](xr, residual=None, gamma=0.0, text_chunks=None)
            raw[r][:, 3 * m:3 * m + 3], lr, lr32 = mixed(wr, Cr, orr["logits"])
            lin_max = max(lin_max, lr)
            lin32_max = max(lin32_max, lr32)
            info["kr"][:, m - 1, d] = kr
    gates["linearity_max_abs"] = lin_max
    gates["linearity_float32_max_abs_observed"] = lin32_max
    return raw, info, gates
