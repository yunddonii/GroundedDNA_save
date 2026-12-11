"""Correctness checks for cc0_core on synthetic inputs only (no model, no data). Exit 1 on any failure."""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cc0_core as C
rng = np.random.default_rng(0); fails = []
def brute(lps):
    best = None
    for seq in itertools.product(*[np.nonzero(np.isfinite(l))[0] for l in lps]):
        b = C.COD[list(seq)].reshape(1, -1)
        if not C.valid(b)[0]: continue
        v = sum(lps[m][seq[m]] for m in range(5))
        if best is None or v > best[0] or (v == best[0] and list(seq) < best[1]): best = (v, list(seq))
    return best
# F2 vs exhaustive search over 6 random codons per slot; integer log-probs make exact ties frequent
for t in range(150):
    lps = []
    for m in range(5):
        l = np.full(64, -np.inf); idx = rng.choice(64, 6, replace=False)
        l[idx] = rng.integers(-4, 1, 6).astype(float) if t % 2 == 0 else rng.normal(size=6); lps.append(l)
    bf = brute(lps)
    got = C.f2_decode([l[None, :] for l in lps])[0].tolist()
    if bf is None: continue
    if got != bf[1]: fails.append(("f2", t, got, bf[1]))
# F1 sets: random draws are always legal; restricted argmax stays inside the set and maximizes there
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "F1_SETS.json")))["sets"]
draw = np.stack([rng.choice(s, 20000) for s in S], 1)
if not C.valid(C.codons_to_bases(draw)).all(): fails.append(("f1_legal",))
lp = rng.normal(size=(64, 64)); lp[:, 5] = lp[:, 7] = 50.0
for m in range(5):
    t1 = C.f1_table(lp, S[m])
    if not np.isin(t1, S[m]).all(): fails.append(("f1_inside", m))
    ref = np.array([max(S[m], key=lambda c: (lp[k, c], -c)) for k in range(64)])
    if not (t1 == ref).all(): fails.append(("f1_argmax", m))
# logp_codon equals the product of per-position softmaxes; its argmax equals the per-position argmax
lg = rng.normal(size=(64, 3, 4)); L = C.logp_codon(lg)
p = np.exp(lg) / np.exp(lg).sum(-1, keepdims=True)
ref = np.log(p[:, 0, C.COD[:, 0]] * p[:, 1, C.COD[:, 1]] * p[:, 2, C.COD[:, 2]])
if not np.allclose(L, ref, atol=1e-12): fails.append(("logp",))
pp = lg.argmax(-1); jj = L.argmax(1)
if not (C.COD[jj] == pp).all(): fails.append(("joint_vs_pos_argmax",))
# validity vs the deployment projection's own check (GF was_valid) on random codes
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageRA"))
sys.path.insert(0, "/home/yschoi/gdna_textdiag")
from slot_aware_projection import gf_batch_project_to_valid
rb = rng.integers(0, 4, (3000, 15)); res = gf_batch_project_to_valid(rb.copy(), gc_min_frac=0.40, gc_max_frac=0.60, max_run=3)
if not (np.asarray(res["was_valid"], bool) == C.valid(rb)).all(): fails.append(("valid_vs_gf",))
vb = C.codons_to_bases(draw[:2000]); r2 = gf_batch_project_to_valid(vb.copy(), gc_min_frac=0.40, gc_max_frac=0.60, max_run=3)
if not (np.asarray(r2["projected_codes"]) == vb).all(): fails.append(("gf_identity_on_valid",))
# collisions: tiny hand case
codes = np.array([[0] * 15, [0] * 15, [0] * 15, [1] * 15]); Y = np.array([[1, 0], [1, 0], [0, 1], [0, 0]])
c = C.collisions(codes, Y)
want = dict(code_collision_pairs=3, collisions_label_sharing=1, collisions_label_disjoint=2, collisions_label_missing=0,
            pairs_labelled=3, pairs_label_disjoint=2, pairs_label_sharing=1)
if any(c[k] != v for k, v in want.items()): fails.append(("collisions", c))
print("FAILS", fails if fails else 0); sys.exit(1 if fails else 0)
