"""RG8 region router (result/analysis/textdiag_2026-10/stageRG8/region_router.py): identity-membership equivalence with the patch router,
mask / lift order, gradients, refusal of unsupported options, install / restore, empty regions."""
import os, sys

import pytest
import torch
import torch.nn.functional as F

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "result/analysis/textdiag_2026-10/stageRG8"))
import region_router as RR                                   # noqa: E402
from models.semantic_router import SemanticSinkhornRouter    # noqa: E402

KW = dict(epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=1.0, adaptive_topp_min=0.6, adaptive_topp_max=0.95)


def _data(B=2, N=24, M=4, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, D, generator=g, dtype=torch.float64), torch.randn(B, M, D, generator=g, dtype=torch.float64)


def test_identity_membership_equals_patch_router():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data()
    B, N, _ = v.shape
    o0 = RR.ORIG_FORWARD(r, visual_tokens=v, text_part_tokens=t, **KW)
    o1 = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _assign=torch.arange(N).expand(B, N), _K=N, **KW)
    for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost"):
        assert torch.allclose(o0[k], o1[k], atol=1e-10, rtol=0), (k, float((o0[k] - o1[k]).abs().max()))


def test_mask_then_lift_equals_lift_then_mask():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data(seed=1)
    o = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _K=4, **KW)
    again = RR.topp_mask(o["routing_matrix_premask"], 0.6, 0.95, False)
    assert torch.allclose(again, o["routing_matrix"], atol=1e-12, rtol=0)
    assert not torch.allclose(o["routing_matrix"], o["routing_matrix_premask"])        # the mask is active


def test_gradients_reach_keys_and_anchors():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data(seed=2)
    v.requires_grad_(True); t.requires_grad_(True)
    o = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _K=4, **KW)
    (o["ot_cost"].sum() + o["semantic_visual_tokens"].pow(2).sum()).backward()
    for x in (v, t):
        assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0


def test_ot_cost_uses_original_patch_cost():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data(seed=3)
    o = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _K=4, **KW)
    cost = 1.0 - F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).transpose(1, 2)
    assert torch.allclose(o["ot_cost"], (o["routing_matrix"] * cost).sum((1, 2)), atol=1e-12, rtol=0)


@pytest.mark.parametrize("opt", [dict(topk_per_patch=2), dict(topp_per_patch=0.5), dict(cost_bias=torch.zeros(2, 24, 4, dtype=torch.float64)),
                                 dict(sparse_ot_gamma=1.0), dict(perplexity_topk=True), dict(specificity_weighted_marginal=True)])
def test_unsupported_options_raise(opt):
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data()
    with pytest.raises(ValueError, match="RG8 region router"):
        RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _K=4, **KW, **opt)


def test_empty_region_is_safe():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data()
    B, N, _ = v.shape; a = torch.zeros(B, N, dtype=torch.long); a[:, N // 2:] = 2      # regions 1 and 3 empty
    o = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _assign=a, _K=4, **KW)
    assert all(torch.isfinite(o[k]).all() for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost"))


def test_install_and_restore():
    try:
        assert RR.install(8) == 8 and SemanticSinkhornRouter.forward is RR.region_forward
        r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data(N=40)
        c0 = RR.STATE["calls"]; r(visual_tokens=v, text_part_tokens=t, **KW); assert RR.STATE["calls"] == c0 + 1
    finally:
        RR.install(0)
    assert SemanticSinkhornRouter.forward is RR.ORIG_FORWARD


def test_plan_gradient_reaches_keys_through_region_means():
    r = SemanticSinkhornRouter(epsilon=0.1, num_iters=20); v, t = _data(seed=4)
    v.requires_grad_(True)
    o = RR.region_forward(r, visual_tokens=v, text_part_tokens=t, _K=4, **KW)
    w = torch.randn(o["routing_matrix"].shape, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    (o["routing_matrix"] * w).sum().backward()                         # only the plan depends on v here
    assert v.grad is not None and float(v.grad.abs().sum()) > 0
