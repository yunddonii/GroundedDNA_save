"""(2026-10-28, addendum PDT) --routing_plan_detach_pool: the local slot pooling reads the OT plan without gradient, so the plan
(caption anchors and routing keys through the router) is trained by the Wasserstein term alone. Drives the real parser, the real model
forward (synthetic CLIP) and the real startup validator."""
from __future__ import annotations

import pytest
import torch

from config import Config
from train_siglip2 import _validate_routing_space_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _pair(seed=0):
    return _build(_model_args(adapter_dropout=0.0), seed=seed), _build(_model_args(adapter_dropout=0.0, routing_plan_detach_pool=True), seed=seed)


def _text_params(m):
    return [p for n, p in m.named_parameters() if n.startswith("text_adapter.")]


def _grads(loss, params):
    g = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return [torch.zeros_like(p) if x is None else x for x, p in zip(g, params)]


def test_parser_default_and_model_attribute():
    assert _args().routing_plan_detach_pool is False and _args("--routing_plan_detach_pool").routing_plan_detach_pool is True
    a, b = _pair()
    assert a.routing_plan_detach_pool is False and b.routing_plan_detach_pool is True


def test_forward_values_are_unchanged():
    a, b = _pair(); inp = _inputs(3)
    oa, ob = _forward(a, inp, with_text=True), _forward(b, inp, with_text=True)
    for k in ("semantic_visual_tokens", "local_routing_matrix", "ot_cost", "codebook_indices"):
        assert torch.equal(oa[k], ob[k]), k


def test_pooled_loss_no_longer_reaches_the_plan_inputs_but_the_values_keep_their_gradient():
    a, b = _pair(); inp = _inputs(4)
    for m, detached in ((a, False), (b, True)):
        o = _forward(m, inp, with_text=True)
        L = o["semantic_visual_tokens"][:, 1:].pow(2).sum()
        gt = _grads(L, _text_params(m))
        nz = any(x.abs().sum() > 0 for x in gt)
        assert nz is (not detached), "the caption anchors reach the pooled tokens only through the plan"
        gv = _grads(L, [p for n, p in m.named_parameters() if n.startswith("visual_adapter.")])
        assert any(x.abs().sum() > 0 for x in gv), "the pooled values keep their gradient"


def test_wasserstein_gradient_is_unchanged():
    a, b = _pair(); inp = _inputs(5)
    ga = _grads(_forward(a, inp, with_text=True)["ot_cost"].sum(), _text_params(a))
    gb = _grads(_forward(b, inp, with_text=True)["ot_cost"].sum(), _text_params(b))
    assert any(x.abs().sum() > 0 for x in ga)
    for x, y in zip(ga, gb):
        assert torch.allclose(x, y, atol=1e-7)


BASE = ("--lambda_wasserstein", "0.05")


def test_validator_passes_defaults_and_the_arm():
    _validate_routing_space_args(_args())
    _validate_routing_space_args(_args(*BASE, "--routing_plan_detach_pool"))


@pytest.mark.parametrize("argv, needle", [
    (("--routing_plan_detach_pool",), "lambda_wasserstein > 0"),
    ((*BASE, "--routing_plan_detach_pool", "--router_type", "cross_attn"), "router_type sinkhorn"),
    ((*BASE, "--routing_plan_detach_pool", "--slot_sequential_residual"), "slot_sequential_residual"),
    ((*BASE, "--routing_plan_detach_pool", "--route_global_text"), "route_global_text"),
    ((*BASE, "--routing_plan_detach_pool", "--routing_space", "clip_dense"), "routing_space adapted"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_routing_space_args(_args(*argv))
