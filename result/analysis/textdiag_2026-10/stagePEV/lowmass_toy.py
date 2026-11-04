"""Low-mass guard toy (2026-11-03; decision_pev_temperature_20261103): one column with 0 < mass < 1e-6, one with zero mass, one normal.
Checks for MEAN and LSE: k == legacy nearest-mean index on the legacy pooled token (clamped denominator), mu == that pooled token;
zero mass -> e = -||C||^2 / D and mu = 0; the normal column under MEAN equals the legacy nearest-mean too; gradients finite."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import pev_quant as Q
torch.manual_seed(0)
B, N, D, L, K = 2, 7, 16, 3, 5
V = torch.randn(B, N, D, requires_grad=True); C = torch.randn(L, K, D) * 3
P = torch.rand(B, N, L); P[:, :, 0] = P[:, :, 0] / P[:, :, 0].sum(1, keepdim=True) * 5e-7     # tiny positive mass on column 0
P[:, :, 1] = 0.0                                                                                 # zero mass on column 1
rep = {}
for mode in ("mean", "lse"):
    r = Q.pev_core(V, P, C, mode, 0.15, 0.3)
    mass = P.sum(1); zl = torch.einsum("bnl,bnd->bld", P, V) / mass.clamp_min(1e-6).unsqueeze(-1)   # legacy pooled (shrunken) token
    k_leg = ((zl.unsqueeze(2) - C.unsqueeze(0)) ** 2).sum(-1).argmin(-1)
    ok_low = bool((r["k"][:, 0] == k_leg[:, 0]).all() and torch.allclose(r["mu"][:, 0], zl[:, 0], atol=1e-6))
    ok_zero = bool((r["k"][:, 1] == k_leg[:, 1]).all() and (r["mu"][:, 1] == 0).all()
                   and torch.allclose(r["e"][:, 1], (-(C[1] * C[1]).sum(-1) / D).expand(B, K)))
    ok_norm_mean = bool((r["k"][:, 2] == k_leg[:, 2]).all()) if mode == "mean" else None
    (r["q_st"].sum() + r["mu"].sum()).backward(); g = V.grad.clone(); V.grad = None
    rep[mode] = {"low_mass_k_and_mu_legacy": ok_low, "zero_mass_previous_fallback": ok_zero, "normal_column_mean_equals_legacy": ok_norm_mean,
                 "low_flag": r["low"].tolist(), "grad_finite": bool(torch.isfinite(g).all())}
# the pre-fix behaviour for reference: MEAN e = sum alpha s with sum alpha = mass / 1e-6 < 1 for column 0
alpha = (P / P.sum(1).clamp_min(1e-6).unsqueeze(1)).transpose(1, 2); S = (2 * torch.einsum("bnd,lkd->blnk", V, C) - (C * C).sum(-1)[None, :, None, :]) / D
k_prefix = torch.einsum("bln,blnk->blk", alpha, S).argmax(-1)
rep["prefix_mean_low_column_index"] = k_prefix[:, 0].tolist(); rep["legacy_low_column_index"] = k_leg[:, 0].tolist()
rep["pass"] = all(rep[m]["low_mass_k_and_mu_legacy"] and rep[m]["zero_mass_previous_fallback"] and rep[m]["grad_finite"] for m in ("mean", "lse")) and rep["mean"]["normal_column_mean_equals_legacy"]
print(json.dumps(rep)); json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke", "lowmass_toy.json"), "w"), indent=1)
