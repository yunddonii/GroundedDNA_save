"""SR contract v2 section 5: retrieval metrics. Pure numpy; no model code.

Conventions
- A query's gallery is restricted to its JUDGED items (mask fixed from annotations only, before any ranking).
- Tie-aware = expectation over every ordering inside each distance tie (McSherry & Najork 2008). For a tie occupying
  ranks s+1..s+t with r relevant inside and c relevant before it, at position k:
      E[rel_k] = r/t,   E[P@k rel_k] = (c r/t + r/t + (k-s-1) q)/k,   q = r(r-1)/(t(t-1)) if t > 1 else 0.
- AP@R denominator = min(n_rel_judged, R); a query with n_judged == 0 or n_rel == 0 is excluded (None).
- P@K uses K' = min(K, n_judged); None when n_judged == 0.
- nDCG@K: linear gain, log2(k+1) discount, expected gain inside a tie = mean gain of the tie; None when IDCG == 0.
- Chance = the same formulas with every judged item in one tie (exact, no permutation sampling).
- legacy_ap_at_r reproduces evaluation_siglip2._ap_at_r (stable ascending sort over the full gallery, denominator =
  relevant hits found in the top R, 0 when none) for the V4 compatibility mode; it is a DIFFERENT metric.
"""
import numpy as np

_H_CACHE = {"h": np.zeros(1)}


def harmonic(n):
    """H[0..n] with H[0] = 0."""
    h = _H_CACHE["h"]
    if len(h) <= n:
        h = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, n + 1, dtype=np.float64))])
        _H_CACHE["h"] = h
    return h


def _q_term(r, t):
    """Pairwise co-relevance inside a tie; t == 1 -> 0 (not 0/0)."""
    r = np.asarray(r, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return np.where(t > 1, r * (r - 1) / np.maximum(t * (t - 1), 1.0), 0.0)


def _ties(dist, rel):
    """Stable groups of equal distance: returns (t, r, s, c) per tie in ascending distance order."""
    dist = np.asarray(dist)
    rel = np.asarray(rel, dtype=np.int64)
    order = np.argsort(dist, kind="stable")
    d_sorted = dist[order]
    r_sorted = rel[order]
    if d_sorted.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z
    starts = np.flatnonzero(np.r_[True, d_sorted[1:] != d_sorted[:-1]])
    t = np.diff(np.r_[starts, d_sorted.size])
    csum = np.r_[0, np.cumsum(r_sorted)]
    r = csum[starts + t] - csum[starts]
    s = starts
    c = csum[starts]
    return t, r, s, c


def tie_ap_at_r(dist, rel, judged=None, R=None):
    """Tie-aware AP@R over the judged gallery. Returns (ap or None, n_rel, n_judged)."""
    dist = np.asarray(dist)
    rel = np.asarray(rel).astype(bool)
    if judged is not None:
        judged = np.asarray(judged).astype(bool)
        dist, rel = dist[judged], rel[judged]
    n = dist.size
    n_rel = int(rel.sum())
    if n == 0 or n_rel == 0:
        return None, n_rel, n
    R = n if R is None else int(R)
    t, r, s, c = _ties(dist, rel)
    H = harmonic(n)
    a = s + 1
    b = np.minimum(s + t, R)
    live = a <= b
    t, r, s, c, a, b = t[live], r[live], s[live], c[live], a[live], b[live]
    A = (c * r + r) / t
    B = _q_term(r, t)
    Hs = H[b] - H[a - 1]
    total = np.sum(A * Hs + B * ((b - a + 1) - (s + 1) * Hs))
    return float(total / min(n_rel, R)), n_rel, n


def tie_precision_at_k(dist, rel, judged=None, K=10):
    """Tie-aware P@K with K' = min(K, n_judged). Returns (p or None, n_judged)."""
    dist = np.asarray(dist)
    rel = np.asarray(rel).astype(bool)
    if judged is not None:
        judged = np.asarray(judged).astype(bool)
        dist, rel = dist[judged], rel[judged]
    n = dist.size
    if n == 0:
        return None, n
    Kp = min(int(K), n)
    t, r, s, c = _ties(dist, rel)
    take = np.clip(Kp - s, 0, t)
    exp_rel = np.sum(take * r / np.maximum(t, 1))
    return float(exp_rel / Kp), n


def tie_ndcg_at_k(dist, gain, judged=None, K=10):
    """Tie-aware nDCG@K (linear gain). Returns (ndcg or None, n_judged)."""
    dist = np.asarray(dist)
    gain = np.asarray(gain, dtype=np.float64)
    if judged is not None:
        judged = np.asarray(judged).astype(bool)
        dist, gain = dist[judged], gain[judged]
    n = dist.size
    if n == 0:
        return None, n
    Kp = min(int(K), n)
    disc = 1.0 / np.log2(np.arange(2, Kp + 2, dtype=np.float64))     # position k=1..Kp
    ideal = np.sort(gain)[::-1][:Kp]
    idcg = float(np.sum(ideal * disc))
    if idcg <= 0.0:
        return None, n
    order = np.argsort(dist, kind="stable")
    d_sorted = dist[order]
    g_sorted = gain[order]
    starts = np.flatnonzero(np.r_[True, d_sorted[1:] != d_sorted[:-1]])
    t = np.diff(np.r_[starts, n])
    gsum = np.r_[0.0, np.cumsum(g_sorted)]
    mean_g = (gsum[starts + t] - gsum[starts]) / t
    pos_mean = np.repeat(mean_g, t)[:Kp]
    return float(np.sum(pos_mean * disc) / idcg), n


def chance_ap_at_r(n_judged, n_rel, R=None):
    """Exact expected AP@R of a uniformly random ranking (all judged items in one tie)."""
    if n_judged == 0 or n_rel == 0:
        return None
    return tie_ap_at_r(np.zeros(n_judged), np.r_[np.ones(n_rel), np.zeros(n_judged - n_rel)], R=R)[0]


def chance_ndcg_at_k(gain, judged=None, K=10):
    """Exact expected nDCG@K of a uniformly random ranking of the judged items (all in one tie)."""
    gain = np.asarray(gain, dtype=np.float64)
    return tie_ndcg_at_k(np.zeros(gain.shape[0]), gain, judged, K=K)


def legacy_ap_at_r(dist, rel, R):
    """Exact copy of evaluation_siglip2._ap_at_r on a stable ascending sort (V4 compatibility mode)."""
    order = np.argsort(np.asarray(dist), kind="stable")
    tgnd = np.asarray(rel)[order][: int(R)]
    tsum = int(tgnd.sum())
    if tsum == 0:
        return 0.0
    tindex = np.where(tgnd == 1)[0] + 1.0
    counts = np.arange(1, tsum + 1, dtype=np.float64)
    return float((counts / tindex).mean())


def legacy_label_relevance(q_mh, g_mh):
    """evaluation_siglip2._compute_relevance with threshold 0: Jaccard of multi-hot labels > 0."""
    Lq = np.asarray(q_mh, dtype=np.float32)
    Ld = np.asarray(g_mh, dtype=np.float32)
    inter = Lq @ Ld.T
    union = Lq.sum(1, keepdims=True) + Ld.sum(1, keepdims=True).T - inter
    S = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return (S > 0.0).astype(np.uint8)


def hamming(q_codes, g_codes, chunk=128):
    """Base-level Hamming distance [Nq, Ng] between integer code arrays [N, L] (each mismatching position counts 1)."""
    q = np.asarray(q_codes)
    g = np.asarray(g_codes)
    assert q.ndim == 2 and g.ndim == 2 and q.shape[1] == g.shape[1]
    out = np.empty((q.shape[0], g.shape[0]), dtype=np.int16)
    for i in range(0, q.shape[0], chunk):
        out[i:i + chunk] = (q[i:i + chunk, None, :] != g[None, :, :]).sum(-1)
    return out


def equality_distance(q_labels, g_labels):
    """Two-level distance for equality-only readings (0 = same cell, 1 = different)."""
    return (np.asarray(q_labels)[:, None] != np.asarray(g_labels)[None, :]).astype(np.int8)


def macro(values):
    """Query-macro mean over non-None values. Returns (mean or None, n_effective)."""
    v = [x for x in values if x is not None]
    return (float(np.mean(v)) if v else None), len(v)


def paired_bootstrap(a, b, n_boot=1000, seed=0):
    """CI of mean(a - b) over queries valid in both (None dropped pairwise). Returns dict. The two arrays must be the
    same query population in the same order (checked upstream); a length mismatch is refused (zip would truncate)."""
    if len(a) != len(b):
        raise ValueError(f"paired_bootstrap: length mismatch {len(a)} != {len(b)}")
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return {"n": 0, "diff": None, "lo": None, "hi": None}
    d = np.asarray([x - y for x, y in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return {"n": len(d), "diff": float(d.mean()), "lo": float(np.quantile(boots, .025)),
            "hi": float(np.quantile(boots, .975)), "n_boot": n_boot, "seed": seed}


def _ratio(num, den):
    return (float(num / den) if den > 0 else None), int(den)


def pair_metrics(equal, share, judged):
    """Pair-level recall / precision / base rate / lift. All inputs bool [Nq, Ng]. NA (None) + support on zero denominators."""
    e = np.asarray(equal, bool) & np.asarray(judged, bool)
    s = np.asarray(share, bool) & np.asarray(judged, bool)
    j = np.asarray(judged, bool)
    es = int((e & s).sum())
    recall, sup_r = _ratio(es, int(s.sum()))
    precision, sup_p = _ratio(es, int(e.sum()))
    base, sup_b = _ratio(int(s.sum()), int(j.sum()))
    lift = (precision / base) if (precision is not None and base not in (None, 0.0)) else None
    return {"recall": recall, "recall_support": sup_r, "precision": precision, "precision_support": sup_p,
            "base_rate": base, "base_support": sup_b, "lift": lift}


def selectivity(equal, share_a, disagree_a, share_b, disagree_b):
    """S(a|b) = P(equal | a shared, b disagree) - P(equal | a disagree, b shared). NA + supports on empty cells."""
    eq = np.asarray(equal, bool)
    c1 = np.asarray(share_a, bool) & np.asarray(disagree_b, bool)
    c2 = np.asarray(disagree_a, bool) & np.asarray(share_b, bool)
    p1, n1 = _ratio(int((eq & c1).sum()), int(c1.sum()))
    p2, n2 = _ratio(int((eq & c2).sum()), int(c2.sum()))
    s = (p1 - p2) if (p1 is not None and p2 is not None) else None
    return {"S": s, "p_a_not_b": p1, "support_a_not_b": n1, "p_b_not_a": p2, "support_b_not_a": n2}
