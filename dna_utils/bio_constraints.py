"""DNA bio-constraint validators + minimum-edit projection.

For DNA-storage applications the synthesizer / sequencer typically requires:

    GC content        :  fraction of {C, G} bases in the strand falls in
                          ``[gc_min, gc_max]``.  Default range here is
                          ``[40%, 60%]`` which on an 18-base code maps to
                          the integer feasible range ``GC count in [8, 10]``.
    Homopolymer       :  no run of identical bases longer than ``max_run``
                          (default 3 -- i.e. ``AAAA`` / ``GGGG`` are bad).

Post-processing protocol (see project notes):

    1) Detect whether each extracted DNA code violates either constraint.
    2) For violating codes, compute the *Hamming-minimum* valid replacement
       via dynamic programming. Edits stay local; valid codes are untouched.
    3) Re-run retrieval on the projected codes and compare mAP.

This file is the (1)+(2) layer. Step (3) is wired in `evaluation_siglip2.py`
behind the ``--bio_project`` CLI flag.
"""

from __future__ import annotations
from numbers import Integral, Real
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------- defaults

# Base index convention -- MUST match `dna_code_utils.BASE_TO_BITS`:
#   A=0  C=1  G=2  T=3
BASE_A, BASE_C, BASE_G, BASE_T = 0, 1, 2, 3
NUM_BASES = 4

_IS_GC = np.array([0, 1, 1, 0], dtype=np.int8)   # [4] -- 1 for C / G

DEFAULT_GC_MIN_FRAC: float = 0.40
DEFAULT_GC_MAX_FRAC: float = 0.60
DEFAULT_MAX_HOMOPOLYMER_RUN: int = 3

# The Hamming objective can have many minimisers.  This string is part of the
# on-disk evaluation protocol: changing the DP traversal or tie comparison must
# produce a new policy/version instead of silently changing paper numbers.
PROJECTION_TIE_POLICY: str = (
    "dp_base_hamming_v1:equal_cost_keeps_first_predecessor_under_"
    "prev_base_ACGT_then_run_asc_then_gc_asc;terminal_base_ACGT_"
    "then_run_asc_then_gc_asc"
)

# (2026-10-30, text-path addendum PB, adopted by the user) Global-first tie-break: the constraints and the
# minimum number of edited bases are those of dp_base_hamming_v1; among the minimum-edit solutions the bases of
# the first codon (the global slot, bases 0..2) are edited first. Edit cost 999 on a global base and 1000 on a
# local one, i.e. cost = 1000*D - G with G <= 3, so one more edit always costs >= 997 more: the policy is
# lexicographic (min total edits, then max global edits = min local edits). Remaining ties follow the v1 order.
# It minimises edited LOCAL BASES, not edited local codons.
PROJECTION_POLICY_DP: str = "dp_base_hamming_v1"
PROJECTION_POLICY_GLOBAL_FIRST: str = "dp_base_hamming_global_first_v1"
GLOBAL_FIRST_N_BASES: int = 3
GLOBAL_FIRST_TIE_POLICY: str = (
    "dp_base_hamming_global_first_v1:lexicographic(min_total_edits,max_global_slot_edits);"
    "global_slot=bases_0-2;edit_cost_global_999_local_1000;remaining_ties=dp_base_hamming_v1_order("
    "prev_base_ACGT_then_run_asc_then_gc_asc;terminal_base_ACGT_then_run_asc_then_gc_asc)"
)
PROJECTION_POLICIES: Dict[str, str] = {
    PROJECTION_POLICY_DP: PROJECTION_TIE_POLICY,
    PROJECTION_POLICY_GLOBAL_FIRST: GLOBAL_FIRST_TIE_POLICY,
}


def _validate_constraint_parameters(
    gc_min_frac: float,
    gc_max_frac: float,
    max_run: int,
) -> Tuple[float, float, int]:
    """Validate the public constraint domain without changing its values."""
    if (not isinstance(gc_min_frac, Real)
            or not isinstance(gc_max_frac, Real)):
        raise TypeError("GC bounds must be real numbers")
    gc_min_frac = float(gc_min_frac)
    gc_max_frac = float(gc_max_frac)
    if not np.isfinite(gc_min_frac) or not np.isfinite(gc_max_frac):
        raise ValueError("GC bounds must be finite")
    if not (0.0 <= gc_min_frac <= gc_max_frac <= 1.0):
        raise ValueError(
            "expected 0 <= gc_min_frac <= gc_max_frac <= 1; got "
            f"{gc_min_frac}, {gc_max_frac}")
    if (isinstance(max_run, (bool, np.bool_))
            or not isinstance(max_run, Integral)
            or int(max_run) < 1):
        raise ValueError(f"max_run must be a positive integer; got {max_run!r}")
    return gc_min_frac, gc_max_frac, int(max_run)


def _validated_code_array(code: np.ndarray, *, ndim: int) -> np.ndarray:
    """Return an int8 view/copy after rejecting lossy or invalid base IDs."""
    arr = np.asarray(code)
    if arr.ndim != ndim:
        shape = getattr(arr, "shape", None)
        raise ValueError(f"expected rank-{ndim} base array, got {shape}")
    if arr.shape[-1] == 0:
        raise ValueError("DNA codes must contain at least one base")
    if (not np.issubdtype(arr.dtype, np.integer)
            or np.issubdtype(arr.dtype, np.bool_)):
        raise TypeError(f"DNA base IDs must have integer dtype; got {arr.dtype}")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= NUM_BASES):
        raise ValueError("DNA base IDs must all lie in {0, 1, 2, 3}")
    return arr.astype(np.int8, copy=False)


def _resolve_gc_count_range(L: int, gc_min_frac: float, gc_max_frac: float) -> Tuple[int, int]:
    """Convert fractional GC bounds to integer counts for length L."""
    if (isinstance(L, (bool, np.bool_))
            or not isinstance(L, Integral)
            or int(L) < 1):
        raise ValueError(f"DNA length must be a positive integer; got {L!r}")
    gc_min_frac, gc_max_frac, _ = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, DEFAULT_MAX_HOMOPOLYMER_RUN)
    gc_min = int(np.ceil (gc_min_frac * L))
    gc_max = int(np.floor(gc_max_frac * L))
    return gc_min, gc_max


# ----------------------------------------------------------------- validators

def is_valid(
    code: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
) -> bool:
    """Single-code validator.

    code : ``[L]`` int array, values in ``{0, 1, 2, 3}``.
    """
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    c = _validated_code_array(code, ndim=1)
    L = c.shape[-1]
    gc_min, gc_max = _resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    # GC content
    gc = int(_IS_GC[c].sum())
    if gc < gc_min or gc > gc_max:
        return False
    # Homopolymer
    run = 1
    for i in range(1, L):
        if c[i] == c[i - 1]:
            run += 1
            if run > max_run:
                return False
        else:
            run = 1
    return True


def violation_report(
    code: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
) -> Dict[str, int]:
    """Itemize what's wrong with `code` (zeros if all good)."""
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    c = _validated_code_array(code, ndim=1)
    L = c.shape[-1]
    gc_min, gc_max = _resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    gc = int(_IS_GC[c].sum())
    gc_under = max(0, gc_min - gc)
    gc_over  = max(0, gc - gc_max)
    # count distinct illegal runs (each contiguous run >max_run counts once)
    homo_runs = 0
    run = 1
    in_bad = False
    for i in range(1, L):
        if c[i] == c[i - 1]:
            run += 1
            if run == max_run + 1 and not in_bad:
                homo_runs += 1
                in_bad = True
        else:
            run = 1
            in_bad = False
    return {
        "gc_count":        gc,
        "gc_min_count":    gc_min,
        "gc_max_count":    gc_max,
        "gc_under":        gc_under,
        "gc_over":         gc_over,
        "homopolymer_runs_over_limit": homo_runs,
    }


def is_valid_batch(
    codes: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
) -> np.ndarray:
    """``[N, L] -> [N] bool``. Vectorized over the batch dim only."""
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    arr = _validated_code_array(codes, ndim=2)
    N, L = arr.shape
    gc_min, gc_max = _resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    gc = _IS_GC[arr].sum(axis=1)                                  # [N]
    gc_ok = (gc >= gc_min) & (gc <= gc_max)                       # [N]
    # homopolymer: any run > max_run anywhere
    same_as_prev = (arr[:, 1:] == arr[:, :-1]).astype(np.int32)   # [N, L-1]
    # cumulative run length: reset at 1 wherever transition; +1 wherever same
    run = np.ones((N, L), dtype=np.int32)
    for i in range(1, L):
        run[:, i] = np.where(same_as_prev[:, i - 1] == 1, run[:, i - 1] + 1, 1)
    homo_ok = (run.max(axis=1) <= max_run)                        # [N]
    return gc_ok & homo_ok


# ----------------------------------------------------------------- DP projection

def project_to_valid(
    code: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
) -> Tuple[np.ndarray, int]:
    """Hamming-minimum valid projection of a SINGLE DNA code via DP.

    Method:
        State at position ``i`` is ``(last_base, run_length, gc_count_so_far)``.
        Transition to base ``b'`` at position ``i+1``:
            run' = run + 1 if b' == last_base else 1   (must be <= max_run)
            gc'  = gc + 1 if b' in {C, G} else gc
            cost = 0 if b' == code[i+1] else 1
        Final accept condition: gc_count_total in [gc_min_count, gc_max_count].
        Return the trajectory minimizing total edit cost.

    Args:
        code : np.ndarray [L]   int values in {0, 1, 2, 3}

    Returns:
        (proj_code, edit_distance)
            proj_code : np.ndarray [L] int8, valid w.r.t. the constraints
            edit_distance : non-negative int (Hamming distance from original).
            edit_distance == 0  -> input was already valid (returned as-is).
            edit_distance == -1 -> no valid trajectory (e.g. impossible
                                   constraint range); original returned unchanged.
    """
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    c = _validated_code_array(code, ndim=1)
    L = c.shape[0]
    if is_valid(c, gc_min_frac, gc_max_frac, max_run):
        return c.copy(), 0

    gc_min, gc_max = _resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    INF = 10 ** 9

    # dp[b][r][g] = min edits to land at end-of-position-i in state (b, r, g)
    R = max_run + 1                     # run index 0..max_run; we use 1..max_run
    G = L + 1                           # gc count 0..L
    dp = np.full((NUM_BASES, R, G), INF, dtype=np.int32)
    # parent[i][b][r][g] = (prev_b, prev_r, prev_g) -- backtrack pointers
    # i ranges over 1..L-1 (transitions from position i-1 to i)
    parent = np.full((L, NUM_BASES, R, G, 3), -1, dtype=np.int32)

    # ---- initialize at position 0 ----
    for b in range(NUM_BASES):
        cost = 0 if int(c[0]) == b else 1
        g0 = int(_IS_GC[b])
        if g0 < G:
            dp[b][1][g0] = cost

    # ---- forward DP ----
    for i in range(1, L):
        new_dp = np.full((NUM_BASES, R, G), INF, dtype=np.int32)
        for b in range(NUM_BASES):
            for r in range(1, max_run + 1):
                for g in range(G):
                    base_cost = dp[b][r][g]
                    if base_cost >= INF:
                        continue
                    for bp in range(NUM_BASES):
                        if bp == b:
                            rp = r + 1
                            if rp > max_run:
                                continue
                        else:
                            rp = 1
                        gp = g + int(_IS_GC[bp])
                        if gp >= G:
                            continue
                        step = 0 if int(c[i]) == bp else 1
                        cand = base_cost + step
                        if cand < new_dp[bp][rp][gp]:
                            new_dp[bp][rp][gp] = cand
                            parent[i][bp][rp][gp][0] = b
                            parent[i][bp][rp][gp][1] = r
                            parent[i][bp][rp][gp][2] = g
        dp = new_dp

    # ---- pick the best terminal state with gc in [gc_min, gc_max] ----
    best_cost = INF
    best_state: Optional[Tuple[int, int, int]] = None
    for b in range(NUM_BASES):
        for r in range(1, max_run + 1):
            for g in range(gc_min, gc_max + 1):
                if dp[b][r][g] < best_cost:
                    best_cost = int(dp[b][r][g])
                    best_state = (b, r, g)

    if best_state is None:
        return c.copy(), -1

    # ---- backtrack ----
    out = np.zeros(L, dtype=np.int8)
    b, r, g = best_state
    out[L - 1] = b
    for i in range(L - 1, 0, -1):
        prev = parent[i][b][r][g]
        prev_b, prev_r, prev_g = int(prev[0]), int(prev[1]), int(prev[2])
        out[i - 1] = prev_b
        b, r, g = prev_b, prev_r, prev_g
    return out, best_cost


def project_to_valid_global_first(
    code: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
    n_global:    int   = GLOBAL_FIRST_N_BASES,
) -> Tuple[np.ndarray, int]:
    """``project_to_valid`` with the global-first tie-break (policy dp_base_hamming_global_first_v1).

    Same state space (last base, run length, GC count so far), same constraints, same minimum number of edited
    bases; an edit at positions ``< n_global`` costs 999, elsewhere 1000. Returns ``(proj_code int8 [L], edit
    count)``, or ``(copy of code, -1)`` when no valid sequence exists -- exactly as ``project_to_valid``.
    """
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    c = _validated_code_array(code, ndim=1)
    L = c.shape[0]
    if is_valid(c, gc_min_frac, gc_max_frac, max_run):
        return c.copy(), 0
    gc_min, gc_max = _resolve_gc_count_range(L, gc_min_frac, gc_max_frac)
    INF = 10 ** 12
    R = max_run + 1
    G = L + 1
    step = np.where(np.arange(L) < int(n_global), 999, 1000).astype(np.int64)
    dp = np.full((NUM_BASES, R, G), INF, dtype=np.int64)
    parent = np.full((L, NUM_BASES, R, G, 3), -1, dtype=np.int64)
    for b in range(NUM_BASES):
        g0 = int(_IS_GC[b])
        if g0 < G:
            dp[b][1][g0] = 0 if int(c[0]) == b else int(step[0])
    for i in range(1, L):
        new_dp = np.full((NUM_BASES, R, G), INF, dtype=np.int64)
        for b in range(NUM_BASES):
            for r in range(1, max_run + 1):
                for g in range(G):
                    base_cost = dp[b][r][g]
                    if base_cost >= INF:
                        continue
                    for bp in range(NUM_BASES):
                        if bp == b:
                            rp = r + 1
                            if rp > max_run:
                                continue
                        else:
                            rp = 1
                        gp = g + int(_IS_GC[bp])
                        if gp >= G:
                            continue
                        cand = base_cost + (0 if int(c[i]) == bp else int(step[i]))
                        if cand < new_dp[bp][rp][gp]:
                            new_dp[bp][rp][gp] = cand
                            parent[i][bp][rp][gp][0] = b
                            parent[i][bp][rp][gp][1] = r
                            parent[i][bp][rp][gp][2] = g
        dp = new_dp
    best_cost = INF
    best_state: Optional[Tuple[int, int, int]] = None
    for b in range(NUM_BASES):
        for r in range(1, max_run + 1):
            for g in range(gc_min, gc_max + 1):
                if dp[b][r][g] < best_cost:
                    best_cost = int(dp[b][r][g])
                    best_state = (b, r, g)
    if best_state is None:
        return c.copy(), -1
    out = np.zeros(L, dtype=np.int8)
    b, r, g = best_state
    out[L - 1] = b
    for i in range(L - 1, 0, -1):
        prev = parent[i][b][r][g]
        b, r, g = int(prev[0]), int(prev[1]), int(prev[2])
        out[i - 1] = b
    return out, int((out != c).sum())


_PROJECT_ONE = {
    PROJECTION_POLICY_DP: project_to_valid,
    PROJECTION_POLICY_GLOBAL_FIRST: project_to_valid_global_first,
}


def batch_project_to_valid(
    codes: np.ndarray,
    gc_min_frac: float = DEFAULT_GC_MIN_FRAC,
    gc_max_frac: float = DEFAULT_GC_MAX_FRAC,
    max_run:     int   = DEFAULT_MAX_HOMOPOLYMER_RUN,
    progress:    bool  = True,
    allow_projection_failures: bool = False,
    *,
    policy:      str   = PROJECTION_POLICY_DP,
) -> Dict[str, np.ndarray]:
    """Per-row projection over a ``[N, L]`` batch.

    Returns:
        {
          "projected_codes" : np.ndarray [N, L] int8,
          "edit_distances"  : np.ndarray [N]    int32  (-1 if no valid solution;
                                                    diagnostic opt-in only),
          "was_valid"       : np.ndarray [N]    bool   (input already valid),
          "compliance_rate" : float    fraction of OUTPUT rows that are valid,
          "mean_edit_distance": float (over all N),
          "projection_policy": str     the full tie-policy string (non-default policies only),
        }
    ``policy`` selects the tie-break among minimum-edit solutions (PROJECTION_POLICIES); the default is the
    original dp_base_hamming_v1, unchanged.
    """
    if policy not in _PROJECT_ONE:
        raise ValueError(f"unknown projection policy {policy!r}; expected one of {sorted(_PROJECT_ONE)}")
    project_one = _PROJECT_ONE[policy]
    gc_min_frac, gc_max_frac, max_run = _validate_constraint_parameters(
        gc_min_frac, gc_max_frac, max_run)
    arr = _validated_code_array(codes, ndim=2)
    N, L = arr.shape
    out_codes = np.empty_like(arr)
    edits     = np.zeros(N, dtype=np.int32)
    was_valid = is_valid_batch(arr, gc_min_frac, gc_max_frac, max_run)        # [N]

    iterator: Iterable[int] = range(N)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, total=N, desc="bio-project")
        except ImportError:
            pass

    for i in iterator:
        if was_valid[i]:
            out_codes[i] = arr[i]
            edits[i]     = 0
            continue
        proj, cost = project_one(arr[i], gc_min_frac, gc_max_frac, max_run)
        out_codes[i] = proj
        edits[i]     = cost

    new_valid = is_valid_batch(out_codes, gc_min_frac, gc_max_frac, max_run)
    n_failed = int((edits < 0).sum())
    if n_failed and not allow_projection_failures:
        raise RuntimeError(
            f"bio-projection failed for {n_failed}/{N} rows; refusing to "
            "return invalid DNA unless allow_projection_failures=True")
    compliance_rate = float(new_valid.mean())
    # only count edit distances on rows whose projection succeeded
    succ_edits = edits[edits >= 0]
    mean_edit  = float(succ_edits.mean()) if succ_edits.size > 0 else 0.0
    return {
        "projected_codes":   out_codes,
        "edit_distances":    edits,
        "was_valid":         was_valid,
        "n_failed":          n_failed,
        "compliance_rate":   compliance_rate,
        "mean_edit_distance": mean_edit,
        # (2026-10-31) the default policy keeps the original key set; validators of sealed outputs require it
        **({} if policy == PROJECTION_POLICY_DP else {"projection_policy": PROJECTION_POLICIES[policy]}),
    }
