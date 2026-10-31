"""(2026-10-25, stage V6 addenda AA / AB) --routing_space clip_dense and --lambda_ground_distill.

CPU only. Real parser, real model (fake CLIP shell with a post_layernorm, cached packed path), real loss, real trainer validator.

Pinned:
  (1) parser defaults 'adapted' / 0.0, closed choices;
  (2) the explicit defaults are bit-identical to a model built without the flags (every output, three forward modes);
  (3) AA, caption-routed training forward: the router's keys are visual_projection(post_layernorm(dense half)) and its anchors the raw
      cached caption embeddings of the four local axes; the slot values are unchanged (the adapted residual half); the plan carries no
      gradient; the student reads the same keys, lives in the projection space and its distillation target is the raw caption anchors;
  (4) AA deployment forward: keys as above, anchors = the student's;
  (5) AB: every output equals the default model's except the added grounding plan, which equals the same router run without gradient on
      the CLIP dense keys and the raw caption anchors with the caption call's kwargs; absent in eval and without captions;
  (6) AB loss = the hand KL over caption rows; its gradient reaches the visual adapter through the caption-routed plan; 0 when off;
  (7) model refusals (no packed cache, AA without a student, AA with axis centring, both on, a backbone without post_layernorm);
  (8) trainer validator refusals / acceptances; the log column only with AB on.
"""
from __future__ import annotations

from unittest import mock

import pytest
import torch
import torch.nn as nn

import model_siglip2 as model_module
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_routing_space_args

from tests.test_train_routing_mode import _B, _H_VIS, _FakeClip, _assert_same_tree, _forward, _inputs, _model_args  # noqa: E402
from tests.test_routing_key_source import _keys, _packed  # noqa: E402

_L = model_module.NUM_LOCAL_PARTS
_MODES = ("train_text", "train_notext", "eval")


class _FakeClipLN(_FakeClip):
    def __init__(self) -> None:
        super().__init__()
        self.model.vision_model.post_layernorm = nn.LayerNorm(_H_VIS)


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    base = dict(axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                free_router="anchors", routing_key_source="packed_residual", adapter_dropout=0.0)
    base.update(kw)
    return _model_args(**base)


def _build(args, seed=0, fake=_FakeClipLN):
    torch.manual_seed(seed)
    with mock.patch.object(model_module, "build_clip_backbone", return_value=fake()):
        return model_module.SigLIP2SemanticOTModel(args).train()


def _run(model, inputs, mode):
    if mode == "eval":
        model.eval()
        try:
            return _forward(model, inputs, with_text=False)
        finally:
            model.train()
    return _forward(model, inputs, with_text=(mode == "train_text"))


def _record_router(model):
    calls = []
    orig = model.router.forward

    def rec(**kw):
        calls.append(kw)
        return orig(**kw)
    model.router.forward = rec
    return calls, orig


def _head(model, K):
    core = model.backbone.model
    with torch.no_grad():
        return core.visual_projection(core.vision_model.post_layernorm(K))


def _strip(out, *keys):
    o = dict(out)
    for k in keys:
        o.pop(k, None)
    return o


# ------------------------------------------------------------------ (1)
def test_parser_defaults_and_choices():
    a = _args()
    assert a.routing_space == "adapted" and a.lambda_ground_distill == 0.0
    assert _args("--routing_space", "clip_dense").routing_space == "clip_dense"
    with pytest.raises(SystemExit):
        _args("--routing_space", "dense")


# ------------------------------------------------------------------ (2)
def test_explicit_defaults_are_bit_identical():
    inputs = _packed(_inputs(), _keys())
    ref = _build(_margs())
    new = _build(_margs(routing_space="adapted", lambda_ground_distill=0.0))
    for mode in _MODES:
        a, b = _run(ref, inputs, mode), _run(new, inputs, mode)
        assert b["ground_plan_premask"] is None
        assert _assert_same_tree(a, b) > 20, mode


# ------------------------------------------------------------------ (3)
def test_clip_dense_training_routes_on_clip_keys_and_raw_captions():
    inputs = _packed(_inputs(), _keys()); K = _keys()
    m = _build(_margs(routing_space="clip_dense"))
    assert m.free_router.dim == m.proj_dim
    calls, _ = _record_router(m)
    out = _run(m, inputs, "train_text")
    keys = _head(m, K)
    assert torch.allclose(calls[0]["visual_tokens"], keys) and not calls[0]["visual_tokens"].requires_grad
    assert torch.equal(calls[0]["text_part_tokens"], inputs["cached_text_part_raw"][:, 1:1 + _L])
    assert torch.allclose(calls[1]["visual_tokens"], keys)                                   # the student's plan reads the same keys
    assert torch.equal(out["free_teacher_anchors"], inputs["cached_text_part_raw"][:, 1:1 + _L])
    assert out["free_anchor_tokens"].shape[-1] == m.proj_dim
    assert not out["local_routing_matrix"].requires_grad                                     # no trainable input to the plan
    ref = _build(_margs())
    o_ref = _run(ref, inputs, "train_text")
    assert torch.equal(out["visual_tokens"], o_ref["visual_tokens"])                          # values = adapted residual half, unchanged
    assert not torch.allclose(out["local_routing_matrix"], o_ref["local_routing_matrix"])


# ------------------------------------------------------------------ (4)
def test_clip_dense_deployment_uses_the_student_anchors_on_clip_keys():
    inputs = _packed(_inputs(), _keys()); K = _keys()
    m = _build(_margs(routing_space="clip_dense"))
    calls, _ = _record_router(m)
    out = _run(m, inputs, "eval")
    assert out["routing_mode"] == "free_router"
    assert torch.allclose(calls[0]["visual_tokens"], _head(m, K))
    assert torch.allclose(calls[0]["text_part_tokens"], m.free_router(_head(m, K)).detach())


# ------------------------------------------------------------------ (5)
def test_ground_distill_adds_only_the_target_plan():
    inputs = _packed(_inputs(), _keys()); K = _keys()
    ref = _build(_margs())
    m = _build(_margs(lambda_ground_distill=0.5))
    for mode in _MODES:
        a, b = _run(ref, inputs, mode), _run(m, inputs, mode)
        if mode != "train_text":
            assert b["ground_plan_premask"] is None, mode
        assert _assert_same_tree(_strip(a, "ground_plan_premask"), _strip(b, "ground_plan_premask")) > 20, mode
    m.eval()
    try:                                                                         # captions present but not training: no target
        assert _forward(m, inputs, with_text=True)["ground_plan_premask"] is None
    finally:
        m.train()
    calls, orig = _record_router(m)
    out = _run(m, inputs, "train_text")
    assert out["ground_plan_premask"] is not None
    kw = dict(calls[0]); kw["visual_tokens"] = _head(m, K); kw["text_part_tokens"] = inputs["cached_text_part_raw"][:, 1:1 + _L]
    with torch.no_grad():
        want = orig(**kw)["routing_matrix_premask"]
    assert torch.allclose(out["ground_plan_premask"], want, atol=1e-6)
    assert not out["ground_plan_premask"].requires_grad
    assert not torch.allclose(out["ground_plan_premask"], out["routing_matrix_premask"].detach())


# ------------------------------------------------------------------ (6)
def _crit(*argv):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", "--free_router", "anchors", "--lambda_plan_distill", "1.0", *argv))


def test_ground_distill_loss_matches_hand_and_reaches_the_adapter():
    inputs = _packed(_inputs(), _keys())
    m = _build(_margs(lambda_ground_distill=0.5))
    out = _run(m, inputs, "train_text")
    res = _crit("--lambda_ground_distill", "0.5")(outputs=out, outputs_notext=None, epoch=0)
    g = out["ground_plan_premask"].float(); t = out["routing_matrix_premask"].float()
    gn, tn = g / g.sum(-1, keepdim=True), t / t.sum(-1, keepdim=True)
    valid = (g.sum(-1) > 0) & (t.sum(-1) > 0)
    kl = (gn * (gn.clamp_min(1e-12).log() - tn.clamp_min(1e-12).log())).sum(-1)
    assert torch.allclose(res["loss_ground_distill"].float(), kl[valid].mean(), atol=1e-6) and float(res["loss_ground_distill"]) > 0
    grads = torch.autograd.grad(res["loss_ground_distill"], list(m.visual_adapter.parameters()), allow_unused=True)
    assert any(x is not None and float(x.abs().sum()) > 0 for x in grads)
    out2 = dict(out); ht = torch.ones(_B, dtype=torch.bool); ht[0] = False; out2["has_text_mask"] = ht      # a caption-less row leaves the mean
    res2 = _crit("--lambda_ground_distill", "0.5")(outputs=out2, outputs_notext=None, epoch=0)
    v2 = valid & ht.unsqueeze(-1)
    assert int(v2.sum()) < int(valid.sum()) and torch.allclose(res2["loss_ground_distill"].float(), kl[v2].mean(), atol=1e-6)
    off = _crit()(outputs=out, outputs_notext=None, epoch=0)
    assert float(off["loss_ground_distill"]) == 0.0
    assert torch.allclose(res["loss"] - off["loss"], 0.5 * res["loss_ground_distill"], atol=1e-5)


# ------------------------------------------------------------------ (7)
@pytest.mark.parametrize("kw,match", [
    (dict(routing_space="clip_dense", routing_key_source="residual"), "packed cache"),
    (dict(lambda_ground_distill=0.5, routing_key_source="residual"), "packed cache"),
    (dict(routing_space="clip_dense", free_router="none"), "requires --free_router anchors"),
    (dict(routing_space="clip_dense", axis_center="anchors"), "axis_center none"),
    (dict(routing_space="clip_dense", lambda_ground_distill=0.5), "needs --routing_space adapted"),
])
def test_model_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        _build(_margs(**kw))


def test_backbone_without_post_layernorm_is_refused_at_the_forward():
    m = _build(_margs(routing_space="clip_dense"), fake=_FakeClip)
    with pytest.raises(RuntimeError, match="post_layernorm"):
        _run(m, _packed(_inputs(), _keys()), "train_text")


# ------------------------------------------------------------------ (8)
_PK = ("--backbone_type", "clip", "--routing_key_source", "packed_residual", "--free_router", "anchors", "--lambda_plan_distill", "1.0")


def test_validator_accepts():
    _validate_routing_space_args(_args())
    _validate_routing_space_args(_args(*_PK, "--routing_space", "clip_dense"))
    _validate_routing_space_args(_args(*_PK, "--lambda_ground_distill", "0.5"))


@pytest.mark.parametrize("argv,match", [
    (("--backbone_type", "clip", "--routing_space", "clip_dense"), "packed cache"),
    (("--backbone_type", "clip", "--lambda_ground_distill", "0.5"), "packed cache"),
    (_PK + ("--routing_space", "clip_dense", "--backbone_type", "siglip2"), "backbone_type clip"),
    (_PK + ("--lambda_ground_distill", "-1"), ">= 0"),
    (_PK + ("--routing_space", "clip_dense", "--lambda_ground_distill", "0.5"), "needs --routing_space adapted"),
    (("--backbone_type", "clip", "--routing_key_source", "packed_residual", "--routing_space", "clip_dense"), "requires --free_router anchors"),
    (_PK + ("--routing_space", "clip_dense", "--axis_center", "anchors"), "axis_center none"),
    (_PK + ("--lambda_ground_distill", "0.5", "--disable_text_supervision"), "disable_text_supervision"),
    (_PK + ("--lambda_ground_distill", "0.5", "--train_routing_mode", "codebook_mean"), "train_routing_mode text"),
])
def test_validator_refuses(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_routing_space_args(_args(*argv))


def test_log_column_only_with_ground_distill():
    assert "loss_ground_distill" not in _build_active_loss_types(_args(*_PK))
    assert "loss_ground_distill" in _build_active_loss_types(_args(*_PK, "--lambda_ground_distill", "0.5"))
