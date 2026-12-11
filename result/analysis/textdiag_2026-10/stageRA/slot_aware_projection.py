"""Global-first bio projection (addendum PB; adopted by the user 2026-10-30). Same constraints (GC count range, max homopolymer run) and the same
minimum number of edited bases as the evaluator's DP (dna_utils.bio_constraints.project_to_valid). One change: an edit at a global-slot base
(bases 0..n_global-1) costs W-1, at a local base W (W = 1000), i.e. cost = 1000*D - G with D = edited bases, G = edited global bases
(0 <= G <= 3); one more edit always costs >= 997 more, so the policy is lexicographic: (1) minimum total edits, (2) among those, maximum global
edits = minimum local edits. Remaining ties are broken exactly as the DP does (first predecessor under prev base ACGT, then run asc, then GC asc;
terminal base ACGT, then run asc, then GC asc). It minimises edited LOCAL BASES, not edited local codons (external review, 2026-10-30).

Revision r1 (2026-10-30, external review items 3-4): inputs are validated on the ORIGINAL array with the evaluator's own validators before any
cast (out-of-range or non-integer base IDs now raise, as in the DP); an infeasible constraint set returns -1 / raises exactly like
batch_project_to_valid (allow_projection_failures honoured, n_failed counted). Outputs on valid inputs are unchanged from r0 (checked against
24,050 saved r0 outputs). Analysis tool only (not imported by any trainer); to be moved into dna_utils when the tree is idle.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/yschoi/gdna_textdiag")
from dna_utils import bio_constraints as BC  # noqa: E402

_IS_GC = np.array([0, 1, 1, 0], dtype=np.int64)   # A, C, G, T
assert list(BC._IS_GC) == list(_IS_GC), BC._IS_GC
W = 1000
N_GLOBAL = 3
GLOBAL_FIRST_POLICY = (
    "dp_base_hamming_global_first_v1:lexicographic(min_total_edits,max_global_slot_edits);global_slot=bases_0-2;"
    "edit_cost_global_999_local_1000;remaining_ties=dp_base_hamming_v1_order(prev_base_ACGT_then_run_asc_then_gc_asc;"
    "terminal_base_ACGT_then_run_asc_then_gc_asc)"
)


def project_global_first(c, gc_min, gc_max, max_run, n_global=N_GLOBAL):
    """One validated code (int array [L], values 0..3) -> (projected int8 [L], edit count) or (copy of c, -1) if no valid sequence exists."""
    L = len(c); INF = 10 ** 12; R = max_run + 1; G = L + 1
    step = np.where(np.arange(L) < n_global, W - 1, W)
    dp = np.full((4, R, G), INF, dtype=np.int64); parent = np.full((L, 4, R, G, 3), -1, dtype=np.int64)
    for b in range(4):
        if _IS_GC[b] < G:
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
            for g in range(max(gc_min, 0), min(gc_max, L) + 1):
                if dp[b][r][g] < best:
                    best, st = dp[b][r][g], (b, r, g)
    if st is None:
        return np.asarray(c, dtype=np.int8).copy(), -1
    out = np.zeros(L, dtype=np.int8); b, r, g = st; out[L - 1] = b
    for i in range(L - 1, 0, -1):
        b, r, g = parent[i][b][r][g]; out[i - 1] = b
    return out, int((out != np.asarray(c)).sum())


def _project_batch(codes, gc_min_frac, gc_max_frac, max_run, allow_projection_failures):
    gc_min_frac, gc_max_frac, max_run = BC._validate_constraint_parameters(gc_min_frac, gc_max_frac, max_run)
    arr = BC._validated_code_array(codes, ndim=2)               # validates dtype / rank / range on the ORIGINAL array, then int8
    N, L = arr.shape
    gc_min, gc_max = BC._resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    was_valid = BC.is_valid_batch(arr, gc_min_frac, gc_max_frac, max_run)
    out = arr.copy(); edits = np.zeros(N, dtype=np.int32); cache = {}
    for i in np.where(~was_valid)[0]:
        k = arr[i].tobytes()
        if k not in cache:
            cache[k] = project_global_first(arr[i], gc_min, gc_max, max_run)
        out[i], edits[i] = cache[k]
    n_failed = int((edits < 0).sum())
    if n_failed and not allow_projection_failures:
        raise RuntimeError(f"bio-projection failed for {n_failed}/{N} rows; refusing to return invalid DNA unless allow_projection_failures=True")
    return arr, out, edits, was_valid, n_failed, (gc_min_frac, gc_max_frac, max_run)


def batch_global_first(codes, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3):
    """Projected codes only (int8 [N, L]); raises on invalid input or an infeasible constraint set."""
    _, out, _, _, _, _ = _project_batch(codes, gc_min_frac, gc_max_frac, max_run, False)
    return out


def gf_batch_project_to_valid(codes, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False, allow_projection_failures=False):
    """Drop-in for dna_utils.batch_project_to_valid (same keys and failure semantics) with the global-first tie-break."""
    arr, out, edits, was_valid, n_failed, (lo, hi, mr) = _project_batch(codes, gc_min_frac, gc_max_frac, max_run, allow_projection_failures)
    new_valid = BC.is_valid_batch(out, lo, hi, mr)
    succ = edits[edits >= 0]
    return {"projected_codes": out, "edit_distances": edits, "was_valid": was_valid, "n_failed": n_failed,
            "compliance_rate": float(new_valid.mean()), "mean_edit_distance": float(succ.mean()) if succ.size else 0.0,
            "projection_policy": GLOBAL_FIRST_POLICY}
