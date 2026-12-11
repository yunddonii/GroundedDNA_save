"""Tier A scorer (2026-11-13, TIERA_DESIGN r2; supervision audit_rigid_u2_tiera_20261113 b95be1f6 section 5). No data access.
Unordered object PAIRS only. Score of DB image x for query {A, B} (lower = closer):
  D(A, B; x) = min{ d(q1(A), c1(x)) + d(q2(B), c2(x)),  d(q1(B), c1(x)) + d(q2(A), c2(x)) }
q_m(A): the RAW query codon of object A's single-object template through slot m's text path; c_m(x): x's FINAL BIOG codon at slot m;
d: base Hamming distance over 3 nt. Partial BIOG of a query is undefined and not used. Triples are refused (a best-2-of-3 score is not AND).
Metrics are tie-aware: expected value over all orders inside each group of equal score (closed forms; checked by enumeration in
tiera_synth_tests.py). A query with no relevant DB image returns None (counted as unavailable, never as a retrieval failure).
2026-11-13 (supervision audit_r2_synthetic_20261113, 45f6a381): evaluate_pair_query() is the single entry point for every real query. It
checks exactly two distinct objects and exactly their four query codons, and decides availability once from the binary AND count, so
that a query with R_AND = 0 is unavailable for EVERY metric (graded nDCG included). pair_scores() now validates its codon keys; the
generic tie-aware metric functions are unchanged."""
import math
import numpy as np


def hamming(a, b):
    """a [..., 3], b [..., 3] integer codons -> base Hamming distance."""
    return (np.asarray(a) != np.asarray(b)).sum(-1)


PAIR_KEYS = {("A", 1), ("A", 2), ("B", 1), ("B", 2)}


def pair_scores(q, db):
    """q: dict with q[(obj, slot)] -> codon [3] for obj in ("A", "B"), slot in (1, 2); db: dict slot -> codons [N, 3]."""
    if set(q) != PAIR_KEYS:
        raise ValueError(f"pair_scores needs exactly the keys {sorted(PAIR_KEYS)}; got {sorted(q)} (extra objects are not silently ignored)")
    s1 = hamming(db[1], q[("A", 1)]) + hamming(db[2], q[("B", 2)])
    s2 = hamming(db[1], q[("B", 1)]) + hamming(db[2], q[("A", 2)])
    return np.minimum(s1, s2)


def refuse_triple(objects):
    if len(objects) != 2:
        raise ValueError(f"Tier A scores unordered object PAIRS only; got {len(objects)} objects (a best-2-of-3 score is not an AND query)")


def _groups(scores):
    """ascending score order -> list of (start, size, member indices)."""
    order = np.argsort(scores, kind="stable"); s = np.asarray(scores)[order]; out = []; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((i, j - i + 1, order[i:j + 1])); i = j + 1
    return out


def tie_ap(scores, rel):
    """Expected AP over random orders within ties; rel binary [N]. None if no relevant item."""
    rel = np.asarray(rel, bool); R = int(rel.sum())
    if R == 0:
        return None
    tot = 0.0; before = 0
    for start, n, idx in _groups(scores):
        r = int(rel[idx].sum())
        if r:
            for k in range(1, n + 1):                                   # position start + k (1-based)
                e_rel_k = r / n
                e_rel_k_times_count = (r / n) * (1.0 + ((k - 1) * (r - 1) / (n - 1) if n > 1 else 0.0))
                tot += (before * e_rel_k + e_rel_k_times_count) / (start + k)
        before += r
    return tot / R


def tie_p_at_k(scores, rel, k):
    rel = np.asarray(rel, bool)
    if rel.sum() == 0:
        return None
    hit = 0.0
    for start, n, idx in _groups(scores):
        if start >= k:
            break
        take = min(n, k - start); hit += take * rel[idx].mean()
    return hit / k


def tie_ndcg_at_k(scores, gain, k):
    """gain [N] >= 0 (graded: number of query labels present); ideal from sorted gains. None if all gains are 0."""
    gain = np.asarray(gain, float)
    if gain.sum() == 0:
        return None
    disc = 1.0 / np.log2(np.arange(2, k + 2)); dcg = 0.0
    for start, n, idx in _groups(scores):
        if start >= k:
            break
        g = gain[idx].mean()
        for p in range(start, min(start + n, k)):
            dcg += g * disc[p]
    ideal = np.sort(gain)[::-1][:k]
    return dcg / float((ideal * disc[:len(ideal)]).sum())


def oracle_p_at_k(R, k):
    return min(R, k) / k


def evaluate_pair_query(objects, codons, db, present, ks=(10, 50)):
    """Single entry point for one unordered object-pair query.
    objects: sequence of object names; must be exactly two distinct names (triples / duplicates raise).
    codons: dict (name, slot) -> raw query codon [3] for exactly those two names and slots 1, 2.
    db: dict slot -> FINAL BIOG codons [N, 3]; present: dict name -> bool [N] (human labels).
    Availability is decided once by R_AND = #images with both objects; R_AND = 0 -> every metric None and eligible False."""
    objects = list(objects); refuse_triple(objects)
    if objects[0] == objects[1]:
        raise ValueError(f"the two objects must differ; got {objects}")
    a, b = objects
    want = {(a, 1), (a, 2), (b, 1), (b, 2)}
    if set(codons) != want:
        raise ValueError(f"codons must hold exactly {sorted(want)}; got {sorted(codons)}")
    if set(present) != {a, b}:
        raise ValueError(f"present must hold exactly the labels of {objects}; got {sorted(present)}")
    pa = np.asarray(present[a], bool); pb = np.asarray(present[b], bool)
    rel = pa & pb; R = int(rel.sum()); gain = pa.astype(float) + pb.astype(float)
    scores = pair_scores({("A", 1): codons[(a, 1)], ("A", 2): codons[(a, 2)], ("B", 1): codons[(b, 1)], ("B", 2): codons[(b, 2)]}, db)
    out = {"objects": (a, b), "R_and": R, "eligible": R > 0, "ap": None, "ndcg": {k: None for k in ks}, "p": {k: None for k in ks},
           "oracle_p": {k: (oracle_p_at_k(R, k) if R > 0 else None) for k in ks}}
    if R == 0:
        return out
    out["ap"] = tie_ap(scores, rel)
    for k in ks:
        out["p"][k] = tie_p_at_k(scores, rel, k); out["ndcg"][k] = tie_ndcg_at_k(scores, gain, k)
    return out
