"""(2026-10-29, stage V6 addendum SOT) --routing_sparse_ot_gamma_per_eps: the plan used downstream (pooling, the Wasserstein term,
routing_matrix, deployment) becomes the quadratically regularised unbalanced OT plan of models/sparse_ot.py with gamma = value x the
current Sinkhorn epsilon; the entropic plan stays routing_matrix_premask (the student side of plan distillation). Drives the real parser,
the real router, the real model forward (synthetic CLIP) and the real startup validator.

Pinned: (1) parser default None; (2) router default path unchanged; (3) router with gamma: routing_matrix = the solver's plan on the
kernel cost (exact zeros), premask = the entropic plan, ot_cost = sum P cost, pooled tokens from P, converged; (4) the Wasserstein
gradient w.r.t. caption anchors and keys = finite differences; (5) router refusals; (6) the model passes gamma = value x current epsilon on
the teacher and deployment calls and none on the student call; the grounding call drops it too; (7) model default unchanged, the arm's
plan has zeros and its Wasserstein gradient reaches the caption anchors (text adapters) and the keys (visual adapter); (8) validator.
"""
from __future__ import annotations

import inspect
import itertools
import re

import pytest
import torch
import torch.nn.functional as F

import model_siglip2 as MS
from config import Config
from models.semantic_router import SemanticSinkhornRouter
from models.sparse_ot import sparse_uot_plan
from train_siglip2 import _validate_routing_space_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

KW = dict(epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=1.0)


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _rin(B=3, N=40, M=4, D=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, D, generator=g).to(dtype), torch.randn(B, M, D, generator=g).to(dtype)


def _cost(v, t):
    return 1.0 - torch.matmul(F.normalize(v, dim=-1), F.normalize(t, dim=-1).transpose(-1, -2))


def _router():
    return SemanticSinkhornRouter(epsilon=0.05, num_iters=20)


# ------------------------------------------------------------------ (1)
def test_parser_default_and_value():
    assert _args().routing_sparse_ot_gamma_per_eps is None
    assert _args("--routing_sparse_ot_gamma_per_eps", "400").routing_sparse_ot_gamma_per_eps == 400.0


# ------------------------------------------------------------------ (2)
def test_router_default_path_unchanged():
    r = _router(); v, t = _rin()
    o1 = r(visual_tokens=v, text_part_tokens=t, **KW)
    o2 = r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=None, **KW)
    for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost"):
        assert torch.equal(o1[k], o2[k]), k
    assert o1["sparse_ot_col_residual"] is None and (o1["routing_matrix"] > 0).all()


# ------------------------------------------------------------------ (3)
def test_router_sparse_plan_replaces_the_entropic_plan_downstream():
    r = _router(); v, t = _rin(); B, N, M = 3, 40, 4; gamma = 2.0
    o0 = r(visual_tokens=v, text_part_tokens=t, **KW)
    o = r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=gamma, **KW)
    C = _cost(v, t)
    P_ref = sparse_uot_plan(C, torch.full((B, N), 1.0 / N), torch.full((B, M), 1.0 / M), gamma, 1.0, 1.0)[0]
    P = o["routing_matrix"]
    assert torch.allclose(P, P_ref, atol=1e-7)
    assert (P == 0).any() and ((P > 0).sum(-1) >= 1).all() and (P >= 0).all()
    assert torch.equal(o["routing_matrix_premask"], o0["routing_matrix_premask"])
    assert not torch.allclose(P, o0["routing_matrix"])
    assert torch.allclose(o["ot_cost"], (P * C).sum((1, 2)), atol=1e-6)
    pooled = torch.einsum("bnm,bnd->bmd", P, v) / P.sum(1).clamp_min(1e-12).unsqueeze(-1)
    assert torch.allclose(o["semantic_visual_tokens"], pooled, atol=1e-6)
    assert o["sparse_ot_col_residual"].shape == (B,) and float(o["sparse_ot_col_residual"].max()) < 1e-10


def test_router_sparse_plan_uses_the_kernel_cost_with_a_cost_bias():
    r = _router(); v, t = _rin(); B, N, M = 3, 40, 4; gamma = 2.0
    bias = 0.1 * torch.randn(B, N, M, generator=torch.Generator().manual_seed(5))
    o = r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=gamma, cost_bias=bias, **KW)
    C = _cost(v, t)
    P_ref = sparse_uot_plan(C - bias, torch.full((B, N), 1.0 / N), torch.full((B, M), 1.0 / M), gamma, 1.0, 1.0)[0]
    assert torch.allclose(o["routing_matrix"], P_ref, atol=1e-7)
    assert torch.allclose(o["ot_cost"], (o["routing_matrix"] * C).sum((1, 2)), atol=1e-6)   # reported on the unbiased cost


# ------------------------------------------------------------------ (4)
def test_router_wasserstein_gradient_matches_finite_differences():
    r = _router(); v, t = _rin(B=1, N=6, D=5, seed=3, dtype=torch.float64); gamma = 1.0
    zeros = int((r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=gamma, **KW)["routing_matrix"] == 0).sum())
    assert zeros > 0, "the check must run in the sparse regime"
    for which in ("t", "v"):
        x = (t if which == "t" else v).clone().requires_grad_(True)

        def f(xx):
            kw = dict(visual_tokens=v, text_part_tokens=xx) if which == "t" else dict(visual_tokens=xx, text_part_tokens=t)
            return r(sparse_ot_gamma=gamma, **kw, **KW)["ot_cost"].sum()
        g, = torch.autograd.grad(f(x), x)
        fd = torch.zeros_like(x); h = 1e-6
        for idx in itertools.product(*[range(s) for s in x.shape]):
            E = torch.zeros_like(x); E[idx] = h
            fd[idx] = (f(x.detach() + E) - f(x.detach() - E)) / (2 * h)
        assert g.abs().sum() > 0
        assert (g - fd).abs().max() < 1e-6 * max(1.0, float(fd.abs().max())), which


# ------------------------------------------------------------------ (5)
@pytest.mark.parametrize("extra", [
    dict(adaptive_topp_min=0.6, adaptive_topp_max=0.95), dict(topk_per_patch=2), dict(topp_per_patch=0.9),
    dict(perplexity_topk=True), dict(codebook_choice_capacity=1.0), dict(specificity_weighted_marginal=True),
    dict(centered_consensus_mask=True), dict(hard_visual_mask=True), dict(ambiguity_topk_threshold=0.5),
    dict(free_part_mask=torch.tensor([False, False, False, True])),
])
def test_router_refuses_masks(extra):
    r = _router(); v, t = _rin()
    with pytest.raises(ValueError, match="sparse_ot_gamma needs"):
        r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=2.0, **{**KW, **extra})


@pytest.mark.parametrize("gamma, lam_b", [(0.0, 1.0), (-1.0, 1.0), (2.0, None)])
def test_router_refuses_bad_gamma_or_hard_columns(gamma, lam_b):
    r = _router(); v, t = _rin()
    with pytest.raises(ValueError, match="sparse_ot_gamma needs"):
        r(visual_tokens=v, text_part_tokens=t, sparse_ot_gamma=gamma, epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=lam_b)


# ------------------------------------------------------------------ (6) / (7)
def _margs(**kw):
    base = dict(sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0, sinkhorn_epsilon_init=1.0, sinkhorn_epsilon_final=0.1,
                sinkhorn_schedule_horizon=5, lambda_wasserstein=0.05, adapter_dropout=0.0)
    base.update(kw)
    return _model_args(**base)


def _record_router(model):
    calls = []
    orig = model.router.forward

    def rec(**kw):
        calls.append(dict(kw))
        return orig(**kw)
    model.router.forward = rec
    return calls


def test_model_passes_gamma_on_teacher_and_deployment_calls_only():
    m = _build(_margs(routing_sparse_ot_gamma_per_eps=400.0, free_router="anchors", axis_center="anchors"), seed=0)
    for ep in (0, 2, 4):
        m.set_current_epoch(ep); eps = m._current_sinkhorn_epsilon()
        calls = _record_router(m)
        m.train(); _forward(m, _inputs(3), with_text=True)
        assert len(calls) == 2, "teacher + student"
        assert calls[0]["sparse_ot_gamma"] == pytest.approx(400.0 * eps)
        assert "sparse_ot_gamma" not in calls[1] and calls[1]["epsilon_override"] == pytest.approx(eps)
        calls.clear(); m.eval()
        with torch.no_grad():
            _forward(m, _inputs(3), with_text=False)
        assert calls and all(c["sparse_ot_gamma"] == pytest.approx(400.0 * eps) for c in calls)
        del m.router.forward


def test_grounding_call_drops_gamma():
    src = inspect.getsource(MS.SigLIP2SemanticOTModel.forward)
    i = src.index('_gkw["text_part_tokens"]'); j = src.index("ground_plan_premask = self.router(**_gkw)")
    assert '_gkw.pop("sparse_ot_gamma", None)' in src[i:j]


def test_model_default_unchanged():
    a = _build(_margs(), seed=0); b = _build(_margs(routing_sparse_ot_gamma_per_eps=None), seed=0); inp = _inputs(3)
    oa, ob = _forward(a, inp, with_text=True), _forward(b, inp, with_text=True)
    for k in ("semantic_visual_tokens", "local_routing_matrix", "ot_cost", "codebook_indices"):
        assert torch.equal(oa[k], ob[k]), k


def test_model_arm_plan_is_sparse_and_its_wasserstein_gradient_reaches_anchors_and_keys():
    m = _build(_margs(routing_sparse_ot_gamma_per_eps=5.0), seed=0); m.set_current_epoch(4)
    o = _forward(m, _inputs(4), with_text=True)
    P = o["local_routing_matrix"]
    assert (P == 0).any() and ((P > 0).sum(-1) >= 1).all()
    L = o["ot_cost"].sum()
    for prefix in ("text_adapter.", "visual_adapter."):
        ps = [p for n, p in m.named_parameters() if n.startswith(prefix)]
        gs = torch.autograd.grad(L, ps, allow_unused=True, retain_graph=True)
        assert any(g is not None and g.abs().sum() > 0 for g in gs), prefix


# ------------------------------------------------------------------ (8)
ARM = ("--routing_adaptive_topp", "--sinkhorn_lambda_a", "1", "--sinkhorn_lambda_b", "1", "--sinkhorn_epsilon_init", "1",
       "--sinkhorn_epsilon_final", "0.1", "--routing_sparse_ot_gamma_per_eps", "400", "--no_routing_adaptive_topp")


def test_validator_passes_defaults_and_the_arm():
    _validate_routing_space_args(_args())
    _validate_routing_space_args(_args(*ARM))
    _validate_routing_space_args(_args("--routing_adaptive_topp", "--no_routing_adaptive_topp"))   # the old flag alone stays legal


@pytest.mark.parametrize("argv, needle", [
    (tuple(a for a in ARM if a != "--no_routing_adaptive_topp"), "add --no_routing_adaptive_topp"),
    ((*ARM, "--routing_topk", "2"), "--routing_topk"),
    ((*ARM, "--routing_topp", "0.9"), "--routing_topp"),
    ((*ARM, "--routing_ambiguity_topk"), "--routing_ambiguity_topk"),
    ((*ARM, "--routing_perplexity_topk"), "--routing_perplexity_topk"),
    ((*ARM, "--routing_codebook_choice"), "--routing_codebook_choice"),
    ((*ARM, "--routing_specificity_marginal"), "--routing_specificity_marginal"),
    ((*ARM, "--routing_centered_consensus_mask"), "--routing_centered_consensus_mask"),
    ((*ARM, "--routing_cls_verified_consensus_mask"), "--routing_cls_verified_consensus_mask"),
    ((*ARM, "--use_null_centroid"), "--use_null_centroid"),
    ((*ARM, "--routing_hard"), "--routing_hard"),
    ((*ARM, "--router_type", "cross_attn"), "router_type sinkhorn"),
    (("--routing_sparse_ot_gamma_per_eps", "400", "--sinkhorn_lambda_a", "1"), "sinkhorn_lambda_b"),
    ((*ARM[:-3], "--routing_sparse_ot_gamma_per_eps", "5", "--no_routing_adaptive_topp"), "must be >= 1"),
    ((*ARM[:-3], "--routing_sparse_ot_gamma_per_eps", "0", "--no_routing_adaptive_topp"), "must be > 0"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=re.escape(needle)):
        _validate_routing_space_args(_args(*argv))
