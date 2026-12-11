"""Item 6 C5 re-check (supervision groundeddna-48): the original coverage DP (item6_constrained_coding.py) scored an empty slot set as 0
instead of excluding it. Recompute with empty sets excluded (-inf), and report whether the original winners had an empty slot.
Saved arrays only. Label: mean over the five slots of the retained codon-use fraction (not whole-image tuple retention).
Sets are optimized on the same pooled val + opt-train-DB usages they are scored on: an in-sample descriptive bound, not held-out."""
import numpy as np, itertools, os, sys
SI = sys.argv[1]
cod = list(itertools.product(range(4), repeat=3)); isgc = np.array([0, 1, 1, 0])
g = np.array([isgc[list(c)].sum() for c in cod])
lead = lambda c: 3 if c[0] == c[1] == c[2] else (2 if c[0] == c[1] else 1)
trail = lambda c: 3 if c[0] == c[1] == c[2] else (2 if c[1] == c[2] else 1)
c0 = np.array([c[0] for c in cod]); c2 = np.array([c[2] for c in cod]); lr = np.array([lead(c) for c in cod]); tr = np.array([trail(c) for c in cod])
prof = np.array(list(itertools.product(range(4), repeat=4)))
okL = (prof[:, c0] >= lr[None]).astype(float); okT = (prof[:, c2] >= tr[None]).astype(float)
ints = [(lo, hi) for lo in range(4) for hi in range(lo, 4)]
okI = np.array([(g >= lo) & (g <= hi) for lo, hi in ints]).astype(float)
Lfrom = np.array([np.ravel_multi_index(tuple(3 - p), (4,) * 4) for p in prof]); FULL = 255
size = np.einsum('lc,tc,ic->lti', okL, okT, okI)
def combos(gc):
    if not gc: return [(ints.index((0, 3)),) * 5]
    return [iv for iv in itertools.product(range(10), repeat=5)
            if sum(ints[i][0] for i in iv) >= 6 and sum(ints[i][1] for i in iv) <= 9]
def best(usage, gc, exclude_empty):
    tabs = [np.einsum('lc,tc,ic,c->lti', okL, okT, okI, usage[m]) for m in range(5)]
    if exclude_empty: tabs = [np.where(size > 0, t, -np.inf) for t in tabs]
    top = (-np.inf, None)
    for iv in combos(gc):
        dp = tabs[0][FULL, :, iv[0]].copy(); arg = []
        for m in range(1, 5):
            M = tabs[m][Lfrom][:, :, iv[m]]
            if m == 4: M = M[:, [FULL]]
            t = dp[:, None] + M; arg.append(t.argmax(0)); dp = t.max(0)
        if dp.max() > top[0]:
            T = [FULL]; Tp = arg[-1][0]
            for m in range(3, -1, -1):
                T.append(int(Tp)); Tp = arg[m - 1][Tp] if m > 0 else Tp
            T = T[::-1]
            sizes = [int(size[FULL if m == 0 else Lfrom[T[m - 1]], T[m], iv[m]]) for m in range(5)]
            top = (dp.max(), sizes)
    return top[0] / 5, top[1]
for ds in ("coco", "nus", "flickr"):
    for s in (42, 43, 44):
        z = np.load(os.path.join(SI, f"out/codes_{ds}_s{s}_P/codes_n20.npz"))
        b = np.concatenate([z["val_base"], z["db_base"]]).reshape(-1, 5, 3); idx = b[:, :, 0] * 16 + b[:, :, 1] * 4 + b[:, :, 2]
        usage = np.stack([np.bincount(idx[:, m], minlength=64) / len(idx) for m in range(5)])
        out = []
        for gc in (False, True):
            v0, s0 = best(usage, gc, False); v1, s1 = best(usage, gc, True)
            out.append(f"{'run+GC' if gc else 'run-only'}: original {v0:.3f} (winner set sizes {s0}) -> empty excluded {v1:.3f} (sizes {s1})")
        print(f"{ds} s{s} P: " + "; ".join(out))
