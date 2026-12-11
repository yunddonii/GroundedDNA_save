"""RG8 (2026-11-02; supervision decision_r4_rg8_20261102.txt): region-unit UOT for SemanticSinkhornRouter, used by EVERY router call
(caption teacher, image-only student distillation, deployment, grounding if enabled) once install(K) has run in the process.

Why a separate file and an entry wrapper (rg8_entry.py) instead of a flag inside models/semantic_router.py / config.py: those files are pinned
by stageV6/SOURCE_DIGESTS_amend21.txt, which the frozen terminal plan checks. The forward below is a complete router forward (not an
evaluation patch over another forward's outputs): it computes its own plan, premask, pooled tokens and ot_cost.

Per call: per-image spherical k-means (K regions, deterministic init = the patch most similar to the image's mean key, then farthest-point;
20 iterations; the R3 / R4 screen rule) on the routing keys, membership under no_grad; region key = mean of member keys (WITH gradient to the
keys); cost 1 - cos(region key, anchor) (the router's cost_mode), epsilon / lambda_a / lambda_b / iterations / column marginal as the router;
row mass = member count / N; the router's own _log_sinkhorn; the confidence-adaptive top-p (models/semantic_router.py 4e rule) on the region
rows with each region's actual row mass; region plan lifted to patches (P[n, m] = P_c[c(n), m] / |c(n)|) for both routing_matrix and
routing_matrix_premask; pooled tokens from the router's input tokens as the router does; ot_cost = sum(lifted postmask P * ORIGINAL patch-anchor
cost) (the existing Wasserstein definition). Options the working recipe does not use (topk / topp / ambiguity / perplexity / codebook-choice /
cost_bias / specificity / consensus / hard visual mask / part_marginal / free_part_mask / sparse OT / partial visual masks) raise.
The cluster UOT is not an exact reduction of the patch UOT (the lift adds -sum Q log n_c to the entropy term)."""
import torch
import torch.nn.functional as F

import models.semantic_router as SRM

ORIG_FORWARD = SRM.SemanticSinkhornRouter.forward
STATE = {"K": 0, "calls": 0}


def kmeans_sph(x, K, iters=20):
    """x [B, N, D] -> membership [B, N] (long). Same rule as stageRK/rk_score.py kmeans_sph (R3 / R4)."""
    xn = F.normalize(x.float(), dim=-1); B, N, _ = xn.shape
    ar = torch.arange(B, device=xn.device)
    mean = F.normalize(xn.mean(1, keepdim=True), dim=-1)
    idx = [(xn @ mean.transpose(1, 2)).squeeze(-1).argmax(1)]
    for _ in range(1, K):
        C = torch.stack([xn[ar, i] for i in idx], 1)
        idx.append((xn @ C.transpose(1, 2)).max(-1).values.argmin(1))
    C = torch.stack([xn[ar, i] for i in idx], 1)
    for _ in range(iters):
        a = (xn @ C.transpose(1, 2)).argmax(-1)
        oh = F.one_hot(a, K).float(); cnt = oh.sum(1)
        newC = F.normalize(oh.transpose(1, 2) @ xn, dim=-1)
        C = torch.where((cnt == 0).unsqueeze(-1), C, newC)
    return (xn @ C.transpose(1, 2)).argmax(-1)


def topp_mask(P, tmin, tmax, use_entropy):
    """models/semantic_router.py 4e on the rows of P [B, U, M]; each row's actual mass is the normaliser and is restored."""
    target = P.sum(dim=-1, keepdim=True).clamp_min(1e-12); Pp = P / target; M = P.shape[-1]
    if use_entropy:
        ent = -(Pp.clamp_min(1e-12) * Pp.clamp_min(1e-12).log()).sum(-1, keepdim=True)
        sig = (ent / torch.log(torch.tensor(float(M), device=P.device, dtype=P.dtype)).clamp_min(1e-12)).clamp(0.0, 1.0)
    else:
        sig = (1.0 - Pp.max(-1, keepdim=True).values).clamp(0.0, 1.0)
    tau = tmin + sig * (tmax - tmin)
    sp, si = Pp.sort(-1, descending=True); cum = sp.cumsum(-1); prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
    ks = prev < tau; ks[..., 0] = True
    keep = torch.zeros_like(P, dtype=torch.bool).scatter_(-1, si, ks)
    Pm = P * keep.to(P.dtype)
    return Pm / Pm.sum(-1, keepdim=True).clamp_min(1e-12) * target


def region_forward(self, visual_tokens, text_part_tokens, visual_mask=None, part_mask=None, epsilon_override=None, topk_per_patch=None,
                   topp_per_patch=None, ambiguity_topk_threshold=None, ambiguity_topk_ambiguous_k=2, adaptive_topp_min=None, adaptive_topp_max=None,
                   adaptive_topp_use_entropy=False, perplexity_topk=False, codebook_choice_capacity=None, codebook_choice_beta=1.0, cost_bias=None,
                   specificity_weighted_marginal=False, centered_consensus_mask=False, hard_visual_mask=False, uot_lambda_a=None, uot_lambda_b=None,
                   part_marginal=None, free_part_mask=None, sparse_ot_gamma=None, _assign=None, _K=None):
    bad = [n for n, v in (("topk_per_patch", topk_per_patch), ("topp_per_patch", topp_per_patch), ("ambiguity_topk_threshold", ambiguity_topk_threshold),
                          ("codebook_choice_capacity", codebook_choice_capacity), ("cost_bias", cost_bias), ("part_marginal", part_marginal),
                          ("free_part_mask", free_part_mask), ("sparse_ot_gamma", sparse_ot_gamma)) if v is not None]
    bad += [n for n, v in (("perplexity_topk", perplexity_topk), ("specificity_weighted_marginal", specificity_weighted_marginal),
                           ("centered_consensus_mask", centered_consensus_mask), ("hard_visual_mask", hard_visual_mask)) if v]
    if visual_mask is not None and not bool(visual_mask.all()):
        bad.append("partial visual_mask")
    if bad:
        raise ValueError("[RG8 region router] unsupported router options: " + ", ".join(bad))
    B, N, D = visual_tokens.shape; Bt, M, Dt = text_part_tokens.shape
    assert B == Bt and D == Dt, (visual_tokens.shape, text_part_tokens.shape)
    K = int(_K if _K is not None else STATE["K"]); assert K >= 1
    v_n = F.normalize(visual_tokens, dim=-1); t_n = F.normalize(text_part_tokens, dim=-1)
    sim = v_n @ t_n.transpose(-1, -2)
    cost = (1.0 - sim) if self.cost_mode == "one_minus_cos" else -sim                    # ORIGINAL patch cost (ot_cost)
    if _assign is None:
        with torch.no_grad():
            _assign = kmeans_sph(visual_tokens.detach(), K)
    oh = F.one_hot(_assign, K).to(visual_tokens.dtype)                                    # [B, N, K]
    cnt = oh.sum(1)                                                                        # [B, K]
    rk = (oh.transpose(1, 2) @ visual_tokens) / cnt.clamp_min(1).unsqueeze(-1)             # [B, K, D], gradient to the keys
    rsim = F.normalize(rk, dim=-1) @ t_n.transpose(-1, -2)
    rcost = (1.0 - rsim) if self.cost_mode == "one_minus_cos" else -rsim
    eps_eff = float(epsilon_override) if epsilon_override is not None else self.epsilon
    log_K = -rcost / max(eps_eff, 1e-6)
    a = cnt / float(N)
    if part_mask is None:
        b = torch.full((B, M), 1.0 / M, device=visual_tokens.device, dtype=visual_tokens.dtype)
    else:
        m_ = part_mask.to(visual_tokens.dtype); b = m_ / m_.sum(dim=1, keepdim=True).clamp_min(1e-12)
    Pc = torch.exp(SRM._log_sinkhorn(log_K, torch.log(a.clamp_min(1e-12)), torch.log(b.clamp_min(1e-12)), num_iters=self.num_iters, epsilon=eps_eff,
                                     lambda_a=uot_lambda_a, lambda_b=uot_lambda_b, free_col_mask=None))
    Pc = Pc * (cnt > 0).unsqueeze(-1).to(Pc.dtype)                                          # empty region: zero mass
    Pc_pre = Pc
    if adaptive_topp_min is not None and adaptive_topp_max is not None:
        tmin, tmax = float(adaptive_topp_min), float(adaptive_topp_max)
        if 0.0 < tmin <= tmax < 1.0:
            Pc = topp_mask(Pc, tmin, tmax, bool(adaptive_topp_use_entropy))
    idx = _assign.unsqueeze(-1).expand(B, N, M)
    lift = lambda Q: torch.gather(Q / cnt.clamp_min(1).unsqueeze(-1), 1, idx)
    P = lift(Pc); P_premask = lift(Pc_pre)
    denom = P.sum(dim=1).clamp_min(1e-12)
    semantic_v = torch.einsum("bnm,bnd->bmd", P, visual_tokens) / denom.unsqueeze(-1)
    ot_cost = (P * cost).sum(dim=(1, 2))
    STATE["calls"] += 1
    return {"routing_matrix": P, "routing_matrix_premask": P_premask, "semantic_visual_tokens": semantic_v, "ot_cost": ot_cost,
            "visual_specificity_mean": None, "visual_marginal_effective_ratio": None, "visual_consensus_mask_ratio": None,
            "visual_consensus_remaining_ratio": None, "visual_consensus_fallback": None, "sparse_ot_col_residual": None}


def install(K):
    """Route every SemanticSinkhornRouter call in this process through region_forward with K regions (K = 0: leave the router untouched)."""
    K = int(K); STATE["K"] = K
    if K > 0:
        SRM.SemanticSinkhornRouter.forward = region_forward
    else:
        SRM.SemanticSinkhornRouter.forward = ORIG_FORWARD
    return K
