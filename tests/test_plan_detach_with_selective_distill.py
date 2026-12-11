"""(2026-10-29, addendum PDS) --routing_plan_detach_pool together with --plan_distill_select kl_lowest --plan_distill_keep 0.5.

The two flags touch different places: the detach acts on the local slot pooling in the model forward, the selection acts on the
student's plan-distillation loss. Pinned here through the real parser, the real startup validators, the real model forward
(synthetic CLIP, free_router anchors) and the real loss:
  (1) both validators accept the combined arm (and each flag alone);
  (2) forward values are unchanged by the detach when the student router is present;
  (3) the selective plan-distillation loss and its kept fraction are the same with and without the detach, and only the selected
      patches send gradient to the student plan;
  (4) with both flags a pooled-token loss no longer reaches the caption anchors, while the Wasserstein term still does.
"""
from __future__ import annotations

import torch

from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_free_router_args, _validate_routing_space_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

_PD = ("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "premask")
_SEL = ("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")
_PDT = ("--lambda_wasserstein", "0.05", "--routing_plan_detach_pool")


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *argv))


def _margs(**kw):
    base = dict(axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                free_router="anchors", adapter_dropout=0.0)
    base.update(kw)
    return _model_args(**base)


def _pair(seed=0):
    return _build(_margs(), seed=seed), _build(_margs(routing_plan_detach_pool=True), seed=seed)


def _grads(loss, params):
    g = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return [torch.zeros_like(p) if x is None else x for x, p in zip(g, params)]


def _text_params(m):
    return [p for n, p in m.named_parameters() if n.startswith("text_adapter.")]


# ------------------------------------------------------------------ (1)
def test_validators_accept_the_combined_arm():
    for argv in ((), _PD + _SEL, _PDT, _PD + _SEL + _PDT):
        a = _args(*argv)
        _validate_routing_space_args(a)
        _validate_free_router_args(a)
    a = _args(*_PD, *_SEL, *_PDT)
    assert a.routing_plan_detach_pool is True and a.plan_distill_select == "kl_lowest" and a.plan_distill_keep == 0.5


# ------------------------------------------------------------------ (2)
def test_forward_values_are_unchanged_with_the_student_router():
    a, b = _pair(); inp = _inputs(3)
    torch.manual_seed(7); oa = _forward(a, inp, with_text=True)
    torch.manual_seed(7); ob = _forward(b, inp, with_text=True)
    assert b.routing_plan_detach_pool is True and a.routing_plan_detach_pool is False
    for k in ("semantic_visual_tokens", "local_routing_matrix", "routing_matrix_premask", "free_plan_premask", "ot_cost", "codebook_indices"):
        assert oa.get(k) is not None, k
        assert torch.equal(oa[k], ob[k]), k


# ------------------------------------------------------------------ (3)
def test_selective_plan_distillation_is_unchanged_by_the_detach():
    a, b = _pair(); inp = _inputs(4); crit = _crit(*_PD, *_SEL)
    torch.manual_seed(7); oa = _forward(a, inp, with_text=True)
    torch.manual_seed(7); ob = _forward(b, inp, with_text=True)
    ra = crit(outputs=oa, outputs_notext=None, epoch=0); rb = crit(outputs=ob, outputs_notext=None, epoch=0)
    assert float(ra["loss_plan_distill"]) > 0
    assert torch.equal(ra["loss_plan_distill"].detach(), rb["loss_plan_distill"].detach())
    assert torch.equal(ra["plan_distill_kept_frac"], rb["plan_distill_kept_frac"])
    assert 0.0 < float(rb["plan_distill_kept_frac"]) < 1.0
    ga = torch.autograd.grad(ra["loss_plan_distill"], oa["free_plan_premask"], retain_graph=True)[0]
    gb = torch.autograd.grad(rb["loss_plan_distill"], ob["free_plan_premask"], retain_graph=True)[0]
    assert torch.equal(ga, gb)
    rowg = gb.abs().sum(-1)                                   # [B, N]: the selected patches only
    assert bool((rowg > 0).any()) and bool((rowg == 0).any())


# ------------------------------------------------------------------ (4)
def test_pooling_detach_still_holds_with_selective_distillation():
    a, b = _pair(); inp = _inputs(5)
    for m, detached in ((a, False), (b, True)):
        torch.manual_seed(7); o = _forward(m, inp, with_text=True)
        gp = _grads(o["semantic_visual_tokens"][:, 1:].pow(2).sum(), _text_params(m))
        assert any(x.abs().sum() > 0 for x in gp) is (not detached), "the caption anchors reach the pooled tokens only through the plan"
        gw = _grads(o["ot_cost"].sum(), _text_params(m))
        assert any(x.abs().sum() > 0 for x in gw), "the Wasserstein term keeps training the plan"
