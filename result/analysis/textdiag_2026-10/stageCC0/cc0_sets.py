"""Stage CC0: freeze the F1 codon sets BEFORE any CC0 outcome. Data-free: the maximum-capacity family of per-slot codon sets
under which ANY concatenation of one codon per slot satisfies the deployment DNA rules (dna_utils/gc_policy.py for L = 15:
GC count in [6, 9], homopolymer run <= 3). Construction and search are copied from review_20261206/item6_constrained_coding.py
(993e0d21); the first maximum in its iteration order is taken (deterministic). Codon index c = 16*b0 + 4*b1 + b2 with A0 C1 G2 T3.
Legality is proved from the sets themselves: (i) sum of per-slot min GC >= 6 and sum of per-slot max GC <= 9; (ii) every adjacent
pair (a in S_m, b in S_m+1) has max run <= 3 in a+b (a run of 4 across three codons contains a full constant middle codon, so the
pair check covers it); (iii) no codon has an internal run > 3 (length 3). Output F1_SETS.json."""
import itertools, json, sys
import numpy as np
cod = list(itertools.product(range(4), repeat=3)); isgc = np.array([0, 1, 1, 0])
g = np.array([isgc[list(c)].sum() for c in cod])
lead = lambda c: 3 if c[0] == c[1] == c[2] else (2 if c[0] == c[1] else 1)
trail = lambda c: 3 if c[0] == c[1] == c[2] else (2 if c[1] == c[2] else 1)
c0 = np.array([c[0] for c in cod]); c2 = np.array([c[2] for c in cod])
lr = np.array([lead(c) for c in cod]); tr = np.array([trail(c) for c in cod])
prof = np.array(list(itertools.product(range(4), repeat=4)))
okL = (prof[:, c0] >= lr[None]).astype(float); okT = (prof[:, c2] >= tr[None]).astype(float)
ints = [(lo, hi) for lo in range(4) for hi in range(lo, 4)]
okI = np.array([(g >= lo) & (g <= hi) for lo, hi in ints]).astype(float)
Lfrom = np.array([np.ravel_multi_index(tuple(3 - p), (4,) * 4) for p in prof]); FULL = 255
def combos():
    return [iv for iv in itertools.product(range(10), repeat=5)
            if sum(ints[i][0] for i in iv) >= 6 and sum(ints[i][1] for i in iv) <= 9]
def chain(tabs, iv):
    dp = tabs[0][FULL, :, iv[0]].copy(); arg = []
    for m in range(1, 5):
        M = tabs[m][Lfrom][:, :, iv[m]]
        if m == 4: M = M[:, [FULL]]
        t = dp[:, None] + M; arg.append(t.argmax(0)); dp = t.max(0)
    return dp.max(), arg
def run15(s):
    b = c = 1
    for i in range(1, len(s)):
        c = c + 1 if s[i] == s[i - 1] else 1; b = max(b, c)
    return b
size = np.einsum('lc,tc,ic->lti', okL, okT, okI)
with np.errstate(divide='ignore'): lv = np.where(size > 0, np.log2(np.maximum(size, 1)), -np.inf)
best = (-np.inf, None)
for iv in combos():
    v, arg = chain([lv] * 5, iv)
    if v > best[0]:
        T = [FULL]; Tp = arg[-1][0]
        for m in range(3, -1, -1):
            T.append(int(Tp)); Tp = arg[m - 1][Tp] if m > 0 else Tp
        T = T[::-1]
        sets = [[j for j in range(64) if okL[FULL if m == 0 else Lfrom[T[m - 1]], j] and okT[T[m], j] and okI[iv[m], j]]
                for m in range(5)]
        best = (v, sets, [ints[i] for i in iv])
v, sets, ivl = best
gmin = [min(int(g[j]) for j in s) for s in sets]; gmax = [max(int(g[j]) for j in s) for s in sets]
pair_bad = sum(run15(cod[a] + cod[b]) > 3 for m in range(4) for a in sets[m] for b in sets[m + 1])
inner_bad = sum(run15(cod[a]) > 3 for s in sets for a in s)
legal = sum(gmin) >= 6 and sum(gmax) <= 9 and pair_bad == 0 and inner_bad == 0
cap = float(sum(np.log2(len(s)) for s in sets))
assert legal and abs(cap - v) < 1e-9, (legal, cap, v)
L = "ACGT"
out = {"rule": "GC count in [6,9] of 15, homopolymer run <= 3 (dna_utils/gc_policy.py, L=15)", "codon_index": "16*b0+4*b1+b2, A0 C1 G2 T3",
       "selection": "first maximum of the item6 capacity DP in its iteration order (data-free)", "capacity_bits": cap,
       "sizes": [len(s) for s in sets], "gc_intervals_declared": ivl, "gc_min_per_slot": gmin, "gc_max_per_slot": gmax,
       "legality": {"sum_gc_min": sum(gmin), "sum_gc_max": sum(gmax), "adjacent_pairs_with_run_gt3": pair_bad,
                    "codons_with_internal_run_gt3": inner_bad, "all_concatenations_legal": legal},
       "sets": sets, "sets_str": [["".join(L[b] for b in cod[j]) for j in s] for s in sets],
       "tie_rule": "restricted argmax of sum_l log p_l(c_l) over c in S_m; exact float64 ties -> smallest codon index"}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(out["sizes"], round(cap, 4), ivl, gmin, gmax, out["legality"])
