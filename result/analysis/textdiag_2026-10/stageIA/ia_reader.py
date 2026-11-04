"""IA reader (2026-11-03; supervision directive_independent_attention_20261103.txt section 2). Replaces SemanticSinkhornRouter.forward in the
process once install(True) has run (through ia_entry.py only).

Per call, with K = the router's visual input and Q = its anchors:
  A[b, m, n] = softmax_n( <Q_m / |Q_m|, K_n / |K_n|> / TAU ),  TAU = .01 fixed for every dataset / train / eval (2026-11-03 supervision
  decision_ia_tau_launch_20261103: changed once from the directive's .1 after a 32-train-row check of .1 / .01 and a 1-epoch smoke showed a
  near-uniform reader at .1; .01 = 1 / the frozen CLIP logit scale 100, a reference scale, not a proven optimum; no grid);
  routing_matrix[b, n, m] = A[b, m, n]  (each axis's patch weights sum to 1; axes are independent: no axis-direction normalisation);
  routing_matrix_premask = routing_matrix (there is no mask); ot_cost = None (no transport problem: no fake OT cost).
Under the IA model configuration K = frozen CLIP visual_projection(post_layernorm(dense half)) (512; --routing_space clip_dense) and Q = the
image-only FreeAnchorRouter(512, 4) anchors (not detached: ia_entry sets _free_router_grad). The model pools its slot tokens from
routing_matrix and its own values (visual_adapter(residual half)): z_m = sum_n A[m, n] V_n / sum_n A[m, n] = sum_n A[m, n] V_n.
Only the padding visual mask is honoured. Every routing option the IA reader does not have (top-k / top-p / adaptive top-p / ambiguity /
perplexity / codebook-choice / cost bias / part mask / part marginal / free part mask / sparse OT / specificity / consensus / hard visual
mask) raises. epsilon_override / uot_lambda_a / uot_lambda_b are Sinkhorn parameters with no meaning here: accepted, ignored, counted."""
import math

import torch
import torch.nn.functional as F

import models.semantic_router as SRM

TAU = 0.01
ORIG_FORWARD = SRM.SemanticSinkhornRouter.forward
STATE = {"on": False, "calls": 0, "ignored_sinkhorn_params": 0, "rows": 0, "entropy_sum": 0.0, "effective_patches_sum": 0.0,
         "max_weight_sum": 0.0, "axis_rows": 0}


def attention(Q, K, visual_mask=None):
    """Q [B, L, D], K [B, N, D] -> A [B, L, N]: per-axis softmax over patches of normalised dot products / TAU."""
    logits = torch.einsum("bld,bnd->bln", F.normalize(Q, dim=-1), F.normalize(K, dim=-1)) / TAU
    if visual_mask is not None:
        logits = logits.masked_fill(~visual_mask.to(torch.bool).unsqueeze(1), -float("inf"))
    return logits.softmax(dim=-1)


def ia_forward(self, visual_tokens, text_part_tokens, visual_mask=None, part_mask=None, epsilon_override=None, topk_per_patch=None,
               topp_per_patch=None, ambiguity_topk_threshold=None, ambiguity_topk_ambiguous_k=2, adaptive_topp_min=None, adaptive_topp_max=None,
               adaptive_topp_use_entropy=False, perplexity_topk=False, codebook_choice_capacity=None, codebook_choice_beta=1.0, cost_bias=None,
               specificity_weighted_marginal=False, centered_consensus_mask=False, hard_visual_mask=False, uot_lambda_a=None, uot_lambda_b=None,
               part_marginal=None, free_part_mask=None, sparse_ot_gamma=None):
    bad = [n for n, v in (("topk_per_patch", topk_per_patch), ("topp_per_patch", topp_per_patch), ("ambiguity_topk_threshold", ambiguity_topk_threshold),
                          ("adaptive_topp_min", adaptive_topp_min), ("adaptive_topp_max", adaptive_topp_max),
                          ("codebook_choice_capacity", codebook_choice_capacity), ("cost_bias", cost_bias), ("part_mask", part_mask),
                          ("part_marginal", part_marginal), ("free_part_mask", free_part_mask), ("sparse_ot_gamma", sparse_ot_gamma)) if v is not None]
    bad += [n for n, v in (("perplexity_topk", perplexity_topk), ("specificity_weighted_marginal", specificity_weighted_marginal),
                           ("centered_consensus_mask", centered_consensus_mask), ("hard_visual_mask", hard_visual_mask)) if v]
    if bad:
        raise ValueError("[IA reader] unsupported router options: " + ", ".join(bad))
    B, N, D = visual_tokens.shape; Bt, L, Dt = text_part_tokens.shape
    assert B == Bt and D == Dt, (visual_tokens.shape, text_part_tokens.shape)
    if epsilon_override is not None or uot_lambda_a is not None or uot_lambda_b is not None:
        STATE["ignored_sinkhorn_params"] += 1
    A = attention(text_part_tokens, visual_tokens, visual_mask)                           # [B, L, N]
    P = A.transpose(1, 2)                                                                 # [B, N, L]
    with torch.no_grad():
        ent = -(A.clamp_min(1e-12) * A.clamp_min(1e-12).log()).sum(-1)                    # [B, L]
        STATE["entropy_sum"] += float(ent.sum()); STATE["effective_patches_sum"] += float(ent.exp().sum())
        STATE["max_weight_sum"] += float(A.max(-1).values.sum()); STATE["axis_rows"] += B * L
    STATE["calls"] += 1; STATE["rows"] += B
    return {"routing_matrix": P, "routing_matrix_premask": P, "semantic_visual_tokens": torch.einsum("bln,bnd->bld", A, visual_tokens),
            "ot_cost": None, "visual_specificity_mean": None, "visual_marginal_effective_ratio": None, "visual_consensus_mask_ratio": None,
            "visual_consensus_remaining_ratio": None, "visual_consensus_fallback": None, "sparse_ot_col_residual": None}


def install(on):
    """on: every SemanticSinkhornRouter call in this process goes through ia_forward; off: the original forward."""
    STATE["on"] = bool(on)
    SRM.SemanticSinkhornRouter.forward = ia_forward if on else ORIG_FORWARD


def summary():
    n = max(STATE["axis_rows"], 1)
    return {"calls": STATE["calls"], "rows": STATE["rows"], "ignored_sinkhorn_params_calls": STATE["ignored_sinkhorn_params"],
            "mean_entropy_nats": STATE["entropy_sum"] / n, "mean_effective_patches": STATE["effective_patches_sum"] / n,
            "mean_max_weight": STATE["max_weight_sum"] / n, "uniform_entropy_196": math.log(196)}
