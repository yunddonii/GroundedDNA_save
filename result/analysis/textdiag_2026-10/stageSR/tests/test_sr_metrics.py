"""V1-V3 (deterministic math) and legacy equivalence for sr_metrics. Brute force = average over every ordering inside ties."""
import itertools
import math
import os
import sys

import numpy as np
import pytest

import sr_metrics as SM

WT = "/home/yschoi/gdna_textdiag"


# ---------------------------------------------------------------- brute force references
def _orderings(dist):
    """Every ranking consistent with ascending distance (all permutations inside each tie)."""
    dist = np.asarray(dist)
    levels = sorted(set(dist.tolist()))
    groups = [list(np.flatnonzero(dist == v)) for v in levels]
    for combo in itertools.product(*[itertools.permutations(gr) for gr in groups]):
        yield [i for part in combo for i in part]


def bf_ap(dist, rel, judged, R):
    dist, rel = np.asarray(dist), np.asarray(rel, bool)
    if judged is not None:
        j = np.asarray(judged, bool)
        dist, rel = dist[j], rel[j]
    n, nrel = len(dist), int(rel.sum())
    if n == 0 or nrel == 0:
        return None
    R = n if R is None else R
    vals = []
    for order in _orderings(dist):
        r = rel[order]
        hits, tot = 0, 0.0
        for k in range(min(R, n)):
            if r[k]:
                hits += 1
                tot += hits / (k + 1)
        vals.append(tot / min(nrel, R))
    return float(np.mean(vals))


def bf_pk(dist, rel, judged, K):
    dist, rel = np.asarray(dist), np.asarray(rel, bool)
    if judged is not None:
        j = np.asarray(judged, bool)
        dist, rel = dist[j], rel[j]
    n = len(dist)
    if n == 0:
        return None
    Kp = min(K, n)
    return float(np.mean([rel[o][:Kp].sum() / Kp for o in _orderings(dist)]))


def bf_ndcg(dist, gain, judged, K):
    dist, gain = np.asarray(dist), np.asarray(gain, float)
    if judged is not None:
        j = np.asarray(judged, bool)
        dist, gain = dist[j], gain[j]
    n = len(dist)
    if n == 0:
        return None
    Kp = min(K, n)
    disc = [1 / math.log2(k + 2) for k in range(Kp)]
    idcg = sum(g * d for g, d in zip(sorted(gain, reverse=True)[:Kp], disc))
    if idcg <= 0:
        return None
    return float(np.mean([sum(gain[o][k] * disc[k] for k in range(Kp)) / idcg for o in _orderings(dist)]))


def _close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


# ---------------------------------------------------------------- V1 hand cases
def test_v1_ranks_1_and_3():
    assert SM.tie_ap_at_r([0, 1, 2], [1, 0, 1], R=3)[0] == pytest.approx(5 / 6, abs=1e-15)


def test_v1_only_rank1_annotated():
    # the rank-3 item is not judged (unobserved) -> AP over the judged list = 1
    assert SM.tie_ap_at_r([0, 1, 2], [1, 0, 1], judged=[1, 1, 0], R=3)[0] == pytest.approx(1.0, abs=1e-15)


def test_v1_perfect():
    assert SM.tie_ap_at_r([0, 1, 2, 3], [1, 1, 0, 0], R=4)[0] == pytest.approx(1.0, abs=1e-15)


def test_v1_all_tied_closed_form():
    N, n, R = 7, 3, 5
    expect = sum((n / N + (k - 1) * n * (n - 1) / (N * (N - 1))) / k for k in range(1, R + 1)) / min(n, R)
    got = SM.tie_ap_at_r(np.zeros(N), [1] * n + [0] * (N - n), R=R)[0]
    assert got == pytest.approx(expect, abs=1e-14)
    assert SM.chance_ap_at_r(N, n, R=R) == pytest.approx(expect, abs=1e-14)


def test_v1_t1_term_is_zero_not_nan():
    q = SM._q_term(np.array([1, 0, 2]), np.array([1, 1, 3]))
    assert np.all(np.isfinite(q)) and q[0] == 0.0 and q[1] == 0.0


# ---------------------------------------------------------------- V2 brute force incl. edge cases
CASES = [
    # dist, rel, judged, R / K
    ([0, 1, 2, 3, 4], [1, 0, 1, 0, 1], None, 5),                 # all singleton ties (t == 1)
    ([0, 0, 1, 1, 1, 2], [1, 0, 1, 1, 0, 1], None, 3),           # cutoff inside a tie
    ([0, 0, 0, 1, 1, 2, 2, 2], [0, 1, 1, 1, 0, 0, 1, 0], None, 4),
    ([1, 1, 1], [1, 1, 1], None, 2),                             # r == t, cutoff inside
    ([0, 1, 1, 2], [0, 0, 0, 0], None, 4),                       # zero relevant -> excluded
    ([0, 1, 1, 2], [1, 0, 1, 0], [0, 0, 0, 0], 4),               # zero judged -> excluded
    ([0, 0, 1, 1, 2, 2, 3], [1, 0, 0, 1, 1, 0, 1], [1, 0, 1, 1, 1, 0, 1], 3),   # unjudged items interleaved
    ([2, 0, 2, 1, 0, 1, 2, 0], [1, 1, 0, 0, 1, 0, 1, 0], [1, 1, 1, 0, 1, 1, 1, 1], 6),
    ([3, 3, 3, 3, 3, 3], [1, 0, 0, 1, 0, 0], None, 6),           # one tie only (chance)
]


@pytest.mark.parametrize("dist,rel,judged,R", CASES)
def test_v2_ap_brute_force(dist, rel, judged, R):
    got = SM.tie_ap_at_r(dist, rel, judged, R=R)[0]
    assert _close(got, bf_ap(dist, rel, judged, R)), (got, bf_ap(dist, rel, judged, R))


@pytest.mark.parametrize("dist,rel,judged,R", CASES)
@pytest.mark.parametrize("K", [1, 2, 3, 10])                      # K = 10 > N_judged
def test_v2_pk_brute_force(dist, rel, judged, R, K):
    got = SM.tie_precision_at_k(dist, rel, judged, K=K)[0]
    assert _close(got, bf_pk(dist, rel, judged, K))


@pytest.mark.parametrize("dist,rel,judged,R", CASES)
@pytest.mark.parametrize("K", [1, 3, 10])
def test_v2_ndcg_brute_force(dist, rel, judged, R, K):
    gain = (np.arange(len(dist)) % 3) / 2.0 * np.asarray(rel)      # graded gains in {0, .5, 1}
    got = SM.tie_ndcg_at_k(dist, gain, judged, K=K)[0]
    assert _close(got, bf_ndcg(dist, gain, judged, K))


def test_v2_random_small_cases():
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(1, 8))
        dist = rng.integers(0, 3, n)
        rel = rng.integers(0, 2, n)
        judged = rng.integers(0, 2, n) if rng.random() < .5 else None
        R = int(rng.integers(1, n + 2))
        assert _close(SM.tie_ap_at_r(dist, rel, judged, R=R)[0], bf_ap(dist, rel, judged, R))
        K = int(rng.integers(1, n + 3))
        assert _close(SM.tie_precision_at_k(dist, rel, judged, K=K)[0], bf_pk(dist, rel, judged, K))


def test_v2_excluded_counts():
    ap, nrel, nj = SM.tie_ap_at_r([0, 1], [0, 0], R=2)
    assert ap is None and nrel == 0 and nj == 2
    ap, nrel, nj = SM.tie_ap_at_r([0, 1], [1, 1], judged=[0, 0], R=2)
    assert ap is None and nj == 0
    assert SM.tie_precision_at_k([0, 1], [1, 0], judged=[0, 0], K=5)[0] is None
    assert SM.tie_ndcg_at_k([0, 1], [0.0, 0.0], K=2)[0] is None      # IDCG == 0 excluded


# ---------------------------------------------------------------- V3 all-tied closed form vs brute force
@pytest.mark.parametrize("N,n,R", [(1, 1, 1), (4, 1, 4), (5, 2, 3), (6, 6, 6), (8, 3, 5), (8, 7, 2)])
def test_v3_all_tied(N, n, R):
    rel = [1] * n + [0] * (N - n)
    assert _close(SM.chance_ap_at_r(N, n, R=R), bf_ap(np.zeros(N), rel, None, R))


# ---------------------------------------------------------------- legacy equivalence (V4 building block)
def test_legacy_matches_evaluation_siglip2():
    sys.path.insert(0, WT)
    import evaluation_siglip2 as E
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = int(rng.integers(1, 60))
        dist = rng.integers(0, 6, n)
        rel = rng.integers(0, 2, n).astype(np.uint8)
        R = int(rng.integers(1, 70))
        order = np.argsort(dist, kind="stable")
        assert SM.legacy_ap_at_r(dist, rel, R) == E._ap_at_r(rel[order], R=R)
    q = rng.integers(0, 2, (9, 5))
    g = rng.integers(0, 2, (11, 5))
    assert np.array_equal(SM.legacy_label_relevance(q, g),
                          E._compute_relevance(None, None, q.astype(np.float32), g.astype(np.float32), threshold=0.0))


def test_hamming_matches_base_hamming():
    sys.path.insert(0, WT)
    import torch
    from dna_utils.dna_code_utils import base_hamming_distance
    rng = np.random.default_rng(5)
    q = rng.integers(0, 4, (13, 15))
    g = rng.integers(0, 4, (17, 15))
    ref = base_hamming_distance(torch.from_numpy(q).long(), torch.from_numpy(g).long()).numpy()
    assert np.array_equal(SM.hamming(q, g, chunk=4), ref)


# ---------------------------------------------------------------- pair metrics / selectivity NA rules
def test_pair_metrics_na_and_support():
    z = np.zeros((2, 3), bool)
    r = SM.pair_metrics(z, z, z)
    assert r["recall"] is None and r["precision"] is None and r["base_rate"] is None and r["lift"] is None
    assert r["recall_support"] == 0 and r["precision_support"] == 0 and r["base_support"] == 0
    eq = np.array([[1, 0, 1], [0, 0, 1]], bool)
    sh = np.array([[1, 1, 0], [0, 0, 1]], bool)
    j = np.ones((2, 3), bool)
    r = SM.pair_metrics(eq, sh, j)
    assert r["recall"] == pytest.approx(2 / 3) and r["precision"] == pytest.approx(2 / 3)
    assert r["base_rate"] == pytest.approx(3 / 6) and r["lift"] == pytest.approx((2 / 3) / .5)


def test_selectivity_na():
    eq = np.ones((1, 2), bool)
    s = SM.selectivity(eq, np.zeros((1, 2), bool), np.zeros((1, 2), bool), np.ones((1, 2), bool), np.zeros((1, 2), bool))
    assert s["S"] is None and s["support_a_not_b"] == 0 and s["support_b_not_a"] == 0


def test_bootstrap_deterministic_and_pairwise_none():
    a = [0.5, None, 0.7, 0.2]
    b = [0.4, 0.3, None, 0.1]
    r1 = SM.paired_bootstrap(a, b, n_boot=200, seed=0)
    r2 = SM.paired_bootstrap(a, b, n_boot=200, seed=0)
    assert r1 == r2 and r1["n"] == 2 and r1["diff"] == pytest.approx(0.1)
    assert SM.macro([None, 1.0, 3.0]) == (2.0, 2)
