"""SIB unit smoke (CPU, no model): q64 normalisation; JS finite / >= 0 / zero for equal q; masked (unknown) candidates receive zero gradient;
relation disjointness / self exclusion on a real graph; sampler determinism, de-duplication, batch size and coverage over 2 epochs."""
import json, math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import sib_core as S
rep = {}
cc = torch.softmax(torch.randn(8, 15, 4), -1); q = S.q64(cc, 2)
rep["q64_sums_to_1_maxdev"] = float((q.sum(1) - 1).abs().max())
r = 0.5 * (q[0:4] + q[4:8]); js = 0.5 * S.kl(q[0:4], r) + 0.5 * S.kl(q[4:8], r)
rep["js_finite_nonneg"] = bool(torch.isfinite(js).all() and (js >= -1e-7).all()); rep["js_le_log2"] = bool((js <= math.log(2) + 1e-6).all())
rep["js_equal_q_zero"] = float((0.5 * S.kl(q[0:1], q[0:1]) * 2).abs().max())
lg = torch.randn(4, 4, requires_grad=True); pos = torch.zeros(4, 4, dtype=torch.bool); pos[0, 1] = True; neg = torch.zeros(4, 4, dtype=torch.bool); neg[0, 2] = True
l, n = S.multi_pos_ce(lg, pos.float(), pos | neg); l.backward()
rep["unknown_candidate_grad_zero"] = bool(lg.grad[0, 3] == 0 and lg.grad[0, 0] == 0); rep["rows_without_positive_no_grad"] = bool((lg.grad[1:] == 0).all())
g = S.load_graph(sys.argv[1]); rows = [int(x) for x in g["edges"][:5].flatten()] + [int(x) for x in g["opt"][:20]]
rows = list(dict.fromkeys(rows))
ok = True
for m in range(4):
    p, a, ng, v = S.relation(g, rows, m)
    ok &= not bool((p & ng).any()) and not bool(p.diagonal().any()) and not bool(ng.diagonal().any()) and bool((a[p] >= 0.995).all())
rep["relation_disjoint_self_excluded_aff_ge_995"] = ok
rep["relation_has_positive_on_some_axis"] = bool(any(S.relation(g, rows, m)[0].any() for m in range(4)))
s1 = S.BalancedSampler(g["opt"], 64, g); s2 = S.BalancedSampler(g["opt"], 64, g)
b1 = [b for _ in range(2) for b in s1]; b2 = [b for _ in range(2) for b in s2]
rep["sampler_deterministic"] = b1 == b2; rep["sampler_batch_size_64_no_dup"] = all(len(b) == 64 and len(set(b)) == 64 for b in b1)
rep["sampler_rows_in_opt"] = set(x for b in b1 for x in b) <= set(int(x) for x in g["opt"])
rep["sampler_coverage_2_epochs"] = len(set(x for b in b1 for x in b)) / len(g["opt"]); rep["sampler_log"] = s1.log
rep["all_true"] = all(v is True for k, v in rep.items() if isinstance(v, bool))
print(json.dumps(rep)); json.dump(rep, open(sys.argv[2], "w"), indent=1)
