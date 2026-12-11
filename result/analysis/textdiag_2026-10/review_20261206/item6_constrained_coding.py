"""Item 6 (user order 2026-12-06): can 'codons that keep the DNA constraints under ANY concatenation' work?
Saved arrays only (stageSI/out/codes_*_P/codes_n20.npz = the 20-iteration deployment codes = logged eval rows); no forward.
Constraints (dna_utils/gc_policy.py, L=15): GC count in [6, 9], homopolymer run <= 3. Base ids A0 C1 G2 T3 (bio_constraints.py).
Exact optimum: any valid per-slot set family is contained in one defined by (GC interval, leading-run caps, trailing-run caps)
with T_m(x) + L_{m+1}(x) <= 3 and sum(min GC) >= 6, sum(max GC) <= 9; a DP over the cap profiles finds the maximum."""
import numpy as np, itertools, glob, os, sys
SI = sys.argv[1]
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
def combos(gc):
    if not gc: return [(ints.index((0, 3)),) * 5]
    return [iv for iv in itertools.product(range(10), repeat=5)
            if sum(ints[i][0] for i in iv) >= 6 and sum(ints[i][1] for i in iv) <= 9]
def chain(tabs, iv, add):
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
out = {}
size = np.einsum('lc,tc,ic->lti', okL, okT, okI)
with np.errstate(divide='ignore'): lv = np.where(size > 0, np.log2(np.maximum(size, 1)), -np.inf)
for name, gc in (("run_only", False), ("run_and_gc", True)):
    best = (-np.inf, None)
    for iv in combos(gc):
        v, arg = chain([lv] * 5, iv, None)
        if v > best[0]:
            T = [FULL]; Tp = arg[-1][0]
            for m in range(3, -1, -1):
                T.append(int(Tp)); Tp = arg[m - 1][Tp] if m > 0 else Tp
            T = T[::-1]
            sets = [[cod[j] for j in range(64) if okL[FULL if m == 0 else Lfrom[T[m - 1]], j] and okT[T[m], j] and okI[iv[m], j]]
                    for m in range(5)]
            best = (v, sets, [ints[i] for i in iv])
    v, sets, ivl = best
    bad = sum(run15(a + b) > 3 for m in range(4) for a in sets[m] for b in sets[m + 1])
    gmin = sum(min(isgc[list(c)].sum() for c in s) for s in sets); gmax = sum(max(isgc[list(c)].sum() for c in s) for s in sets)
    ok_gc = (not gc) or (gmin >= 6 and gmax <= 9)
    print(f"{name}: capacity {v:.2f} of 30 bits; per-slot sizes {[len(s) for s in sets]}; GC intervals {ivl}; "
          f"adjacent pairs violating run<=3: {bad}; GC sum range [{gmin},{gmax}] ok={ok_gc}")
    assert bad == 0 and ok_gc
for ds in ("coco", "nus", "flickr"):
    rows = []
    for s in (42, 43, 44):
        z = np.load(os.path.join(SI, f"out/codes_{ds}_s{s}_P/codes_n20.npz"))
        b = np.concatenate([z["val_base"], z["db_base"]]); cb = np.concatenate([z["val_cb"], z["db_cb"]])
        gcn = isgc[b].sum(1); rm = np.array([run15(r) for r in b])
        b3 = b.reshape(-1, 5, 3); idx = b3[:, :, 0] * 16 + b3[:, :, 1] * 4 + b3[:, :, 2]
        det = all(len(set(idx[cb[:, m] == k, m])) <= 1 for m in range(5) for k in np.unique(cb[:, m]))
        distinct = [len(np.unique(idx[:, m])) for m in range(5)]
        usage = np.stack([np.bincount(idx[:, m], minlength=64) / len(idx) for m in range(5)])
        covs = {}
        for name, gc in (("run_only", False), ("run_and_gc", True)):
            tabs = [np.einsum('lc,tc,ic,c->lti', okL, okT, okI, usage[m]) for m in range(5)]
            covs[name] = max(chain(tabs, iv, None)[0] for iv in combos(gc)) / 5
        rows.append((s, ((gcn < 6) | (gcn > 9)).mean(), (rm >= 4).mean(), ((gcn < 6) | (gcn > 9) | (rm >= 4)).mean(),
                     det, distinct, covs["run_only"], covs["run_and_gc"]))
    for r in rows:
        print(f"{ds} s{r[0]} P (val+DB {len(b)}): raw GC outside [6,9] {r[1]:.3f}; run>=4 {r[2]:.3f}; either (projection must edit) "
              f"{r[3]:.3f}; codeword->codon deterministic {r[4]}; distinct codons per slot {r[5]}; "
              f"max share of codon uses inside a valid set: run-only {r[6]:.3f}, run+GC {r[7]:.3f}")
