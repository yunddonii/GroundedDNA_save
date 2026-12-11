"""Addendum PB verification of the global-first projection (2026-10-30). On real deployed codes (COCO / NUS / Flickr base s42 dumps) and
20,000 random 15-mers: (1) every output satisfies the constraints; (2) per row, its edit count equals the evaluator DP's minimum; (3) per row,
it edits the global slot at least as often as the DP; (4) brute force on every row whose minimum is 1 or 2 edits: among ALL minimum-edit
valid sequences, the largest possible number of global-slot edits equals ours (optimality of the tie-break); plus (5) the drop-in
gf_batch_project_to_valid returns the evaluator's keys. Prints the invalid-reason breakdown and per-slot edit shares."""
import itertools, os, sys
import numpy as np

sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dna_utils import bio_constraints as BC
from slot_aware_projection import batch_global_first, gf_batch_project_to_valid

GMIN, GMAX = BC._resolve_gc_count_range(15, .40, .60)
raw = {k: np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"postbio/raw/{k}_base_s42.npy")).astype(np.int8) for k in ("coco", "nus", "flickr25k")}
rng = np.random.default_rng(0); raw["random"] = rng.integers(0, 4, size=(20000, 15)).astype(np.int8)


def gc(c): return int(np.isin(c, [1, 2]).sum())
def maxrun(c):
    m = r = 1
    for i in range(1, len(c)):
        r = r + 1 if c[i] == c[i - 1] else 1; m = max(m, r)
    return m


def brute_max_global(c, k):
    best = -1
    for pos in itertools.combinations(range(15), k):
        for subs in itertools.product(*[[b for b in range(4) if b != c[p]] for p in pos]):
            x = c.copy(); x[list(pos)] = subs
            if GMIN <= gc(x) <= GMAX and maxrun(x) <= 3:
                best = max(best, sum(p < 3 for p in pos))
    return best


allok = True
for k, R in raw.items():
    dp = BC.batch_project_to_valid(R, .40, .60, 3, progress=False)
    P, E = dp["projected_codes"].astype(np.int8), dp["edit_distances"]
    G = batch_global_first(R).astype(np.int8); Eg = (G != R).sum(1)
    inv = ~dp["was_valid"]
    lowgc = np.array([gc(c) < GMIN for c in R]); higc = np.array([gc(c) > GMAX for c in R]); hp = np.array([maxrun(c) > 3 for c in R])
    c1 = BC.is_valid_batch(G, .40, .60, 3).all(); c2 = bool((Eg == E).all())
    gdp = (P[:, :3] != R[:, :3]).sum(1); ggf = (G[:, :3] != R[:, :3]).sum(1); c3 = bool((ggf >= gdp).all())
    rows = np.where(inv & (E <= 2))[0]; bad = 0
    for i in rows:
        if brute_max_global(R[i], int(E[i])) != int(ggf[i]):
            bad += 1
    c4 = bad == 0
    d = gf_batch_project_to_valid(R); c5 = set(d) >= {"projected_codes", "edit_distances", "compliance_rate", "mean_edit_distance"} and np.array_equal(d["projected_codes"], G)
    ok = c1 and c2 and c3 and c4 and c5; allok = allok and ok
    sl = lambda X: " / ".join(f"{((X.reshape(-1, 5, 3) != R.reshape(-1, 5, 3)).any(-1)[:, j]).mean():.3f}" for j in range(5))
    print(f"{k}: rows {len(R)}, invalid {inv.mean():.3f} (GC low {lowgc[inv].mean():.2f}, GC high {higc[inv].mean():.2f}, run > 3 {hp[inv].mean():.2f} of invalid); "
          f"edits mean {E.mean():.3f}; (1) valid {c1} (2) same edit count {c2} (3) global edits >= DP {c3} (4) brute-force optimal on {len(rows)} rows: "
          f"{len(rows) - bad} ok (5) drop-in {c5}")
    print(f"   codon changed per slot (global, 1..4): DP {sl(P)} | global-first {sl(G)}")
print("ALL CHECKS PASS" if allok else "A CHECK FAILED"); sys.exit(0 if allok else 1)
