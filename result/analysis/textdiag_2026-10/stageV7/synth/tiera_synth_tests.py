"""Synthetic tests for tiera_scorer.py (no data). Brute-force enumeration of within-tie orders is the reference for every tie-aware metric."""
import itertools, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tiera_scorer as T

FAIL = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); (None if ok else FAIL.append(name))


def brute(scores, fn):
    """mean of fn(order) over every order that sorts by score with ties permuted."""
    vals = []
    for start, n, idx in T._groups(scores):
        vals.append(list(itertools.permutations(idx)))
    out = []
    for combo in itertools.product(*vals):
        out.append(fn([i for grp in combo for i in grp]))
    return float(np.mean(out))

def ap_order(order, rel):
    hits = 0; s = 0.0
    for p, i in enumerate(order, 1):
        if rel[i]:
            hits += 1; s += hits / p
    return s / rel.sum()

rng = np.random.default_rng(0)
# 1-3: tie-aware AP, P@k (k cutting a tie group), nDCG@k against enumeration
ok_ap = ok_p = ok_n = True
for t in range(200):
    n = int(rng.integers(3, 8)); scores = rng.integers(0, 3, n); rel = rng.random(n) < .5
    if rel.sum() == 0:
        rel[0] = True
    gain = rel * rng.integers(1, 3, n)
    k = int(rng.integers(1, n + 1))
    ok_ap &= abs(T.tie_ap(scores, rel) - brute(scores, lambda o: ap_order(o, rel))) < 1e-12
    ok_p &= abs(T.tie_p_at_k(scores, rel, k) - brute(scores, lambda o: rel[o[:k]].mean() * min(k, n) / k)) < 1e-12
    if gain.sum() > 0:
        disc = 1 / np.log2(np.arange(2, k + 2)); idcg = (np.sort(gain)[::-1][:k] * disc[:min(k, n)]).sum()
        ok_n &= abs(T.tie_ndcg_at_k(scores, gain, k) - brute(scores, lambda o: (gain[o[:k]] * disc[:len(o[:k])]).sum() / idcg)) < 1e-12
check("tie-aware AP == enumeration (200 random cases)", ok_ap)
check("tie-aware P@k == enumeration, k may cut a tie group", ok_p)
check("tie-aware nDCG@k == enumeration", ok_n)
sc = np.array([0, 1, 1, 1, 2]); rl = np.array([0, 1, 0, 0, 1], bool)
check("k inside a tie group: P@2 = (0 + 1/3) / 2", abs(T.tie_p_at_k(sc, rl, 2) - (1 / 3) / 2) < 1e-12)

# 4: DB permutation invariance (tie-aware) vs DB-order tie-break dependence
N = 60; scores = rng.integers(0, 4, N); rel = rng.random(N) < .3; perm = rng.permutation(N)
check("tie-aware AP invariant to DB order", abs(T.tie_ap(scores, rel) - T.tie_ap(scores[perm], rel[perm])) < 1e-12)
def ap_dborder(sc, rl):
    return ap_order(list(np.argsort(sc, kind="stable")), rl)
check("DB-order tie-break AP does change (shows why tie-aware)", abs(ap_dborder(scores, rel) - ap_dborder(scores[perm], rel[perm])) > 1e-6)

# 5: A-only / B-only / both / none; order of A and B in the query does not matter
cod = {"A": np.array([0, 1, 2]), "B": np.array([3, 3, 0]), "X": np.array([1, 2, 3]), "Y": np.array([2, 0, 1])}
q = {("A", 1): cod["A"], ("A", 2): cod["A"], ("B", 1): cod["B"], ("B", 2): cod["B"]}
db = {1: np.stack([cod["A"], cod["B"], cod["A"], cod["X"], cod["X"]]), 2: np.stack([cod["B"], cod["A"], cod["Y"], cod["B"], cod["Y"]])}
labels = ["A,B (A in slot 1)", "A,B (B in slot 1)", "A only", "B only", "none"]
s = T.pair_scores(q, db)
check("both-present images score 0 in either slot order", s[0] == 0 and s[1] == 0, str(dict(zip(labels, s.tolist()))))
check("both < one-only < none", max(s[0], s[1]) < min(s[2], s[3]) and max(s[2], s[3]) < s[4])
qs = {("A", 1): cod["B"], ("A", 2): cod["B"], ("B", 1): cod["A"], ("B", 2): cod["A"]}
check("D(A, B) == D(B, A)", bool((T.pair_scores(qs, db) == s).all()))
# 6: zero-positive query
check("no relevant image -> None for AP / P@k / nDCG", T.tie_ap(s, np.zeros(5, bool)) is None and T.tie_p_at_k(s, np.zeros(5, bool), 2) is None and T.tie_ndcg_at_k(s, np.zeros(5), 2) is None)
check("oracle P@50 ceiling min(R,50)/50", T.oracle_p_at_k(7, 50) == 7 / 50 and T.oracle_p_at_k(80, 50) == 1.0)
# 7: triple counterexample: best-2-of-3 ranks an image without C at the top
cod["C"] = np.array([1, 1, 1])
def naive_triple(objs, db):
    best = None
    for a, b in itertools.permutations(objs, 2):
        v = T.hamming(db[1], cod[a]) + T.hamming(db[2], cod[b]); best = v if best is None else np.minimum(best, v)
    return best
dbt = {1: np.stack([cod["A"], cod["A"]]), 2: np.stack([cod["B"], cod["C"]])}          # image 0 has A, B (no C); image 1 has A, C (no B)
nt = naive_triple(["A", "B", "C"], dbt)
check("counterexample kept: best-2-of-3 gives 0 to images missing a named object", nt[0] == 0 and nt[1] == 0, f"(naive scores {nt.tolist()})")
try:
    T.refuse_triple(["A", "B", "C"]); refused = False
except ValueError:
    refused = True
check("refuse_triple guard raises on 3 objects (guard alone)", refused)

# 8 (2026-11-13, audit_r2_synthetic 45f6a381): the single entry point evaluate_pair_query
def raises(fn):
    try:
        fn(); return False
    except ValueError:
        return True
cA, cB = {("A", 1): cod["A"], ("A", 2): cod["A"]}, {("B", 1): cod["B"], ("B", 2): cod["B"]}
dbp = {1: np.stack([cod["A"], cod["X"]]), 2: np.stack([cod["Y"], cod["B"]])}           # image 0: A only; image 1: B only -> R_AND = 0
prs = {"A": np.array([True, False]), "B": np.array([False, True])}
gain_partial = prs["A"].astype(float) + prs["B"].astype(float)
nd_generic = T.tie_ndcg_at_k(T.pair_scores({**cA, **cB}, dbp), gain_partial, 2)
check("gap reproduced: generic graded nDCG@2 on a partial-only DB is 1.0", nd_generic is not None and abs(nd_generic - 1.0) < 1e-12)
ev = T.evaluate_pair_query(["A", "B"], {**cA, **cB}, dbp, prs, ks=(2,))
check("entry point: R_AND = 0 -> not eligible and AP / P@k / nDCG@k / oracle all None",
      ev["R_and"] == 0 and ev["eligible"] is False and ev["ap"] is None and ev["p"][2] is None and ev["ndcg"][2] is None and ev["oracle_p"][2] is None)
qC = {**cA, **cB, ("C", 1): cod["C"], ("C", 2): cod["C"]}
check("pair_scores rejects an extra object's codons (C not silently ignored)", raises(lambda: T.pair_scores(qC, dbp)))
check("entry point rejects a triple", raises(lambda: T.evaluate_pair_query(["A", "B", "C"], qC, dbp, {**prs, "C": np.array([False, False])})))
check("entry point rejects extra codons for a pair", raises(lambda: T.evaluate_pair_query(["A", "B"], qC, dbp, prs)))
check("entry point rejects duplicate objects", raises(lambda: T.evaluate_pair_query(["A", "A"], {**cA}, dbp, {"A": prs["A"]})))
ev2 = T.evaluate_pair_query(["A", "B"], {**cA, **cB}, db, {"A": np.array([1, 1, 1, 0, 0], bool), "B": np.array([1, 1, 0, 1, 0], bool)}, ks=(2, 5))
rel2 = np.array([1, 1, 0, 0, 0], bool); gain2 = np.array([2, 2, 1, 1, 0], float)
check("entry point on an eligible query equals the generic tie-aware metrics",
      ev2["eligible"] and abs(ev2["ap"] - T.tie_ap(s, rel2)) < 1e-12 and abs(ev2["p"][2] - T.tie_p_at_k(s, rel2, 2)) < 1e-12
      and abs(ev2["ndcg"][5] - T.tie_ndcg_at_k(s, gain2, 5)) < 1e-12 and ev2["R_and"] == 2 and abs(ev2["oracle_p"][5] - 2 / 5) < 1e-12)
print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
