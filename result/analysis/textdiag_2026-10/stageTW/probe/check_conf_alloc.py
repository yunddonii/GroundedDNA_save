"""Small fixed checks of conf_alloc.py's pure functions (stage TW; no model, no data). Exit 0 only if every check holds.
Rows from PREREGISTRATION_TR section 1 (BU0 / TR examples), the one-slot threshold b / (1 + b - a) and the k caps of each window,
tie-averaged Spearman, NA rules (constant k / constant q1 -> rho None; empty q1 bin -> mean_k None; one-valued histogram -> entropy 0),
JSON with allow_nan=False, and the non-finite / negative guard (must fail, never clamp)."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "conf_alloc.py")).read()
body = src[src.index("\nM = 4\n"):src.index("\ndef state_digest")]          # pure part only (no router_probe / torch import)
ns = {"np": np}
exec(body, ns)
kc, sp, rd, guard = ns["kept_count"], ns["spearman"], ns["readings"], ns["assert_plans_valid"]
res = {}
q = np.array([[.4, .3, .2, .1], [.25] * 4, [.7, .1, .1, .1], [.5, .3, .1, .1]])
res["NUS .4/.8 BU0 = 2,3,1,2"] = kc(q, .4, .8, False).tolist() == [2, 3, 1, 2]
res["NUS .4/.8 TR = 3,4,1,2"] = kc(q, .4, .8, True).tolist() == [3, 4, 1, 2]
res["COCO .6/.95 uniform keeps 4 (BU0 and TR)"] = kc(q[1:2], .6, .95, False)[0] == 4 == kc(q[1:2], .6, .95, True)[0]
d = np.random.default_rng(0).dirichlet([.5] * 4, 200000)
for (a, b), cap in (((.6, .95), 4), ((.4, .8), 3), ((.3, .7), 3), ((.2, .6), 2)):
    k = kc(d, a, b, False); thr = b / (1 + b - a)
    res[f"{a}/{b}: q1 >= b/(1+b-a) <=> k = 1"] = bool((k[d.max(-1) >= thr + 1e-9] == 1).all() and (k[d.max(-1) < thr - 1e-9] > 1).all())
    res[f"{a}/{b}: max k = {cap}"] = int(k.max()) == cap
res["spearman perfect negative = -1"] = abs(sp([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
res["spearman tie-averaged = .894427"] = abs(sp([1, 1, 2, 2], [1, 2, 3, 4]) - 0.8944271909999159) < 1e-12
res["spearman constant y -> None"] = sp([.3, .5, .7], [2, 2, 2]) is None
res["spearman constant x -> None"] = sp([.5, .5, .5], [1, 2, 3]) is None
r = rd(np.array([.9, .95, .99]), np.array([1, 1, 1]))
res["constant k: k_constant, rho None, entropy 0"] = r["k_constant"] is True and r["spearman_q1_k"] is None and r["k_hist_entropy_norm"] == 0.0
res["empty q1 bin -> mean_k None, n 0"] = all(b["mean_k"] is None and b["n"] == 0 for b in r["by_q1_bin"] if b["q1_bin"][1] <= .9)
res["readings JSON with allow_nan=False"] = bool(json.dumps(r, allow_nan=False))
ok_pre, ok_post = np.full((2, 3, 4), .25), np.full((2, 3, 4), .25)
try:
    guard(ok_pre, ok_post, "X"); res["guard passes a finite non-negative plan"] = True
except SystemExit:
    res["guard passes a finite non-negative plan"] = False
for name, arr in (("nan", np.nan), ("inf", np.inf), ("negative", -1e-6)):
    bad = ok_post.copy(); bad[0, 0, 0] = arr
    try:
        guard(ok_pre, bad, "X"); res[f"guard fails on {name}"] = False
    except SystemExit:
        res[f"guard fails on {name}"] = True
# (12-10, supervision TW-PROBE-Q-DENOMINATOR) q must be block 4e's P_prob = premask / max(premask row sum, 1e-12), not premask / post-mask
# row sum. prod4e replicates models/semantic_router.py block 4e with both clamps (target_row_sum and the kept-mass rescale).
nr = ns["normalize_rows"]


def prod4e(P, a, b):
    target = np.maximum(P.sum(-1, keepdims=True), 1e-12)
    Pp = P / target
    tau = a + np.clip(1.0 - Pp.max(-1, keepdims=True), 0.0, 1.0) * (b - a)
    idx = np.argsort(-Pp, -1, kind="stable"); srt = np.take_along_axis(Pp, idx, -1)
    prev = np.concatenate([np.zeros_like(srt[..., :1]), np.cumsum(srt, -1)[..., :-1]], -1)
    ks = prev < tau; ks[..., 0] = True
    keep = np.zeros_like(P, dtype=bool); np.put_along_axis(keep, idx, ks, -1)
    Pm = P * keep
    return Pp, Pm / np.maximum(Pm.sum(-1, keepdims=True), 1e-12) * target


ce = np.array([[[0.9, 0.3, 0.2, 0.1]]]) * 1e-12
Pp, post = prod4e(ce, .4, .8)
ok, qn, cov = nr(ce, post)
q_old = ce[ok] / post.sum(-1)[ok][:, None]
res["counterexample: post mass 1.35e-12 -> eligible"] = bool(ok.all()) and abs(post.sum() - 1.35e-12) < 1e-24
res["counterexample: q1 = production .6 (old post-mass denominator gave .667)"] = abs(qn.max() - 0.6) < 1e-12 and abs(q_old.max() - 2 / 3) < 1e-12
res["counterexample: kept count 1 from q = observed 1"] = kc(qn, .4, .8, False).tolist() == [1] == (post > 0).sum(-1).ravel().tolist()
res["counterexample: rescale-clamp and mass-deviation rows counted"] = cov["kept_mass_at_or_below_floor_rows"] == 1 and \
    cov["eligible_mass_not_preserved_rows"] == 1 and cov["pre_mass_at_or_below_floor_rows"] == 0
rng = np.random.default_rng(1)
P = rng.dirichlet([.5] * 4, (50, 196)) * rng.uniform(1e-3, 1e-2, (50, 196, 1))
for (a, b) in ((.6, .95), (.4, .8), (.3, .7)):
    Pp, post = prod4e(P, a, b)
    ok, qn, cov = nr(P, post)
    res[f"normal rows {a}/{b}: q = production P_prob, kept count = observed, no clamp rows"] = bool(ok.all()) and \
        np.abs(qn - Pp[ok]).max() < 1e-12 and (kc(qn, a, b, False) == (post[ok] > 0).sum(-1)).all() and \
        cov["kept_mass_at_or_below_floor_rows"] == cov["pre_mass_at_or_below_floor_rows"] == cov["eligible_mass_not_preserved_rows"] == 0 \
        and cov["eligible_max_rel_mass_deviation"] < 1e-12
tiny = np.concatenate([P[:1, :2], np.array([[[0.5, 0.3, 0.1, 0.1]]]) * 1e-13], 1)
_, post = prod4e(tiny, .4, .8)
ok, qn, cov = nr(tiny, post)
res["premask mass 1e-13: target clamp counted, row excluded"] = cov["pre_mass_at_or_below_floor_rows"] == 1 and cov["zero_or_tiny_rows"] == 1 \
    and cov["pre_eligible_excluded_by_post_rows"] == 0 and qn.shape == (2, 4)
for k, v in res.items():
    print(("PASS " if v else "FAIL ") + k)
print("ALL PASS" if all(res.values()) else "FAILED", f"{sum(res.values())}/{len(res)}")
sys.exit(0 if all(res.values()) else 1)
