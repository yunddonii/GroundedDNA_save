# Synthetic Dirichlet rows (not real plans): entropy-order reversals of current top-p, entropy top-k (A), and three combinations.
import numpy as np
M = 4
def H(q):
    q = np.clip(q, 1e-12, None); return -(q * np.log(q)).sum(-1)
def k_topp(q, tmin, tmax):                      # production rule (semantic_router 4e, q_max signal): keep while prev_cum < tau
    tau = tmin + (1 - q.max(-1)) * (tmax - tmin)
    s = -np.sort(-q, -1); prev = np.concatenate([np.zeros((len(q), 1)), np.cumsum(s, -1)[:, :-1]], -1)
    keep = prev < tau[:, None]; keep[:, 0] = True
    return keep.sum(-1)
def k_A(q):
    return np.clip(np.floor(np.exp(H(q)) + .5), 1, M).astype(int)
def masked(q, k):                               # keep top-k (stable: lower index on ties), renormalize
    o = np.argsort(-q, -1, kind="stable"); r = np.empty_like(o); np.put_along_axis(r, o, np.arange(M)[None].repeat(len(q), 0), -1)
    m = q * (r < k[:, None]); return m / m.sum(-1, keepdims=True)
def rev(h, k, rng, n=200_000):
    i = rng.integers(0, len(h), n); j = rng.integers(0, len(h), n)
    ok = h[i] != h[j]; a = np.where(h[i] < h[j], i, j)[ok]; b = np.where(h[i] < h[j], j, i)[ok]
    return (k[a] > k[b]).mean()
rng = np.random.default_rng(20261209)
for alpha in (.3, 1.0):
    q = rng.dirichlet([alpha] * M, 200_000); h = H(q)
    for name, (tmin, tmax) in (("COCO", (.6, .95)), ("NUS", (.4, .8))):
        kp = k_topp(q, tmin, tmax); ka = k_A(q)
        kmin = np.minimum(kp, ka); kmax = np.maximum(kp, ka)
        kseq = np.minimum(kp, k_A(masked(q, kp)))   # top-p first, then entropy top-k on the masked row
        out = {"top-p only": kp, "A only": ka, "min": kmin, "max": kmax, "top-p then A": kseq}
        print(f"alpha {alpha} {name}: " + "; ".join(f"{n} mean k {v.mean():.2f} rev {100*rev(h, v, rng):.2f}%" for n, v in out.items()))
# the entropy counterexample rows used in the 12-08 explanation, COCO window
q2 = np.array([[.55, .15, .15, .15], [.46, .33, .105, .105]])
kp = k_topp(q2, .6, .95); ka = k_A(q2)
print("rows H", H(q2).round(4), "top-p", kp, "A", ka, "min", np.minimum(kp, ka), "max", np.maximum(kp, ka),
      "seq", np.minimum(kp, k_A(masked(q2, kp))))
