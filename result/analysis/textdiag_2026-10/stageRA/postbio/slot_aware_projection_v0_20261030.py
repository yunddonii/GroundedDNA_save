"""Addendum PB follow-up (2026-10-30): the bio DP projection (dna_utils.bio_constraints.project_to_valid) keeps the FIRST minimum it meets,
so among equal-edit solutions its edits land at the END of the 15-base code -- the last local slot (scene / condition). This module is the
same DP (same constraints: GC count range, max homopolymer run; same minimum number of edits) with one change in the tie-break: an edit at a
global-slot position (bases 0-2) costs W-1, at a local position W (W = 1000 > 15), so the minimum Hamming distance is unchanged and, among
minimum solutions, edits go to the global slot first. Analysis tool only (not imported by any trainer).
"""
import numpy as np

_IS_GC = np.array([0, 1, 1, 0], dtype=np.int64)   # dna_utils.bio_constraints._IS_GC (A, C, G, T) -- asserted at import below
W = 1000


def project_global_first(c, gc_min, gc_max, max_run, n_global=3):
    L = len(c); INF = 10 ** 12; R = max_run + 1; G = L + 1
    step = np.where(np.arange(L) < n_global, W - 1, W)
    dp = np.full((4, R, G), INF, dtype=np.int64); parent = np.full((L, 4, R, G, 3), -1, dtype=np.int64)
    for b in range(4):
        dp[b][1][_IS_GC[b]] = 0 if c[0] == b else step[0]
    for i in range(1, L):
        nd = np.full((4, R, G), INF, dtype=np.int64)
        for b in range(4):
            for r in range(1, R):
                for g in range(G):
                    bc = dp[b][r][g]
                    if bc >= INF:
                        continue
                    for bp in range(4):
                        rp = r + 1 if bp == b else 1
                        if rp > max_run:
                            continue
                        gp = g + _IS_GC[bp]
                        if gp >= G:
                            continue
                        cand = bc + (0 if c[i] == bp else step[i])
                        if cand < nd[bp][rp][gp]:
                            nd[bp][rp][gp] = cand; parent[i][bp][rp][gp] = (b, r, g)
        dp = nd
    best, st = INF, None
    for b in range(4):
        for r in range(1, R):
            for g in range(gc_min, gc_max + 1):
                if dp[b][r][g] < best:
                    best, st = dp[b][r][g], (b, r, g)
    out = np.zeros(L, dtype=np.int64); b, r, g = st; out[L - 1] = b
    for i in range(L - 1, 0, -1):
        b, r, g = parent[i][b][r][g]; out[i - 1] = b
    return out


def batch_global_first(codes, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3):
    import sys
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    from dna_utils import bio_constraints as BC
    assert list(BC._IS_GC) == list(_IS_GC), BC._IS_GC
    gc_min, gc_max = BC._resolve_gc_count_range(codes.shape[1], gc_min_frac, gc_max_frac)
    valid = BC.is_valid_batch(codes.astype(np.int8), gc_min_frac, gc_max_frac, max_run)
    out = codes.astype(np.int64).copy(); cache = {}
    for i in np.where(~valid)[0]:
        k = codes[i].tobytes()
        if k not in cache:
            cache[k] = project_global_first(codes[i].astype(np.int64), gc_min, gc_max, max_run)
        out[i] = cache[k]
    assert BC.is_valid_batch(out.astype(np.int8), gc_min_frac, gc_max_frac, max_run).all()
    return out


def gf_batch_project_to_valid(codes, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False, allow_projection_failures=False):
    """Drop-in for dna_utils.batch_project_to_valid (same return keys) using the global-first tie-break. Used by the evaluator patch
    (stageT/score_test_codes_gf.py) so the retrieval scorer projects exactly as postbio_score.py --mode BIOG does."""
    import sys
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    from dna_utils import bio_constraints as BC
    arr = np.ascontiguousarray(codes).astype(np.int8)
    was_valid = BC.is_valid_batch(arr, gc_min_frac, gc_max_frac, max_run)
    proj = batch_global_first(arr, gc_min_frac, gc_max_frac, max_run).astype(np.int8)
    edits = (proj != arr).sum(1).astype(np.int32)
    new_valid = BC.is_valid_batch(proj, gc_min_frac, gc_max_frac, max_run)
    return {"projected_codes": proj, "edit_distances": edits, "was_valid": was_valid, "n_failed": 0,
            "compliance_rate": float(new_valid.mean()), "mean_edit_distance": float(edits.mean())}
