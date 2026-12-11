"""(2026-10-09, Stage S1) --routing_key_source {residual, packed_residual, packed_dense}.

CPU-only. Drives the real parser, the real model (fake CLIP shell, cached path) and
the real trainer validator. No dataset, cache or GPU.

What is pinned:
  (1) parser default "residual", closed choices.
  (2) the default is bit-identical to a model built without the attribute
      (training forward with and without captions, deployment forward).
  (3) packed_residual on packed tokens [V | K] equals residual on V: K is ignored.
  (4) packed_dense on [V | V] equals packed_residual on [V | V].
  (5) packed_dense on [V | K]: the routing equals that of a residual model fed K
      (the router sees adapter(K)), while the visual tokens and the pooled slot
      tokens come from adapter(V) (values), not from the keys.
  (6) refusals: wrong token width in either direction, the live path, constructor
      conflicts, an unknown value.
  (7) the trainer validator, and its position in main().
"""
from __future__ import annotations

import ast
import inspect

import pytest
import torch

import train_siglip2
from config import Config
from train_siglip2 import _validate_anchor_source_args, _validate_routing_key_source_args

from tests.test_train_routing_mode import (  # noqa: E402  (shared fixtures)
    _B, _H_VIS, _N, _assert_same_tree, _build, _forward, _inputs, _model_args,
)


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _strip(out: dict) -> dict:
    o = dict(out); o.pop("routing_key_source", None)
    return o


def _keys(seed: int = 99) -> torch.Tensor:
    return torch.randn(_B, _N, _H_VIS, generator=torch.Generator().manual_seed(seed)) * 3.0


def _packed(inputs: dict, keys: torch.Tensor) -> dict:
    return dict(inputs, cached_visual_tokens_raw=torch.cat([inputs["cached_visual_tokens_raw"], keys], dim=-1))


def _eval_forward(model, inputs):
    model.eval()
    try:
        return _forward(model, inputs, with_text=False)
    finally:
        model.train()


_MODES = ("train_text", "train_notext", "eval")


def _run(model, inputs, mode):
    if mode == "eval":
        return _eval_forward(model, inputs)
    return _forward(model, inputs, with_text=(mode == "train_text"))


# --------------------------------------------------------------- (1) parser

def test_parser_default_is_residual_and_choices_are_closed():
    assert _args().routing_key_source == "residual"
    assert _args("--routing_key_source", "packed_dense").routing_key_source == "packed_dense"
    with pytest.raises(SystemExit):
        _args("--routing_key_source", "dense")


# ------------------------------------------------------------ (2) defaults

def test_default_is_bit_identical_to_a_model_built_without_the_attribute():
    inputs = _inputs()
    ref = _build(_model_args())
    new = _build(_model_args(routing_key_source="residual"))
    for mode in _MODES:
        a, b = _run(ref, inputs, mode), _run(new, inputs, mode)
        assert _assert_same_tree(a, b) > 20, mode
        assert b["routing_key_source"] == "residual"


# ------------------------------------------- (3) packed_residual ignores keys

def test_packed_residual_equals_residual_on_the_value_half():
    inputs = _inputs()
    ref = _build(_model_args(adapter_dropout=0.0))
    new = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_residual"))
    for mode in _MODES:
        a = _run(ref, inputs, mode)
        b = _run(new, _packed(inputs, _keys()), mode)
        assert b["routing_key_source"] == "packed_residual"
        assert _assert_same_tree(_strip(a), _strip(b)) > 20, mode


# ------------------------------- (4) packed_dense with keys == values is a no-op

def test_packed_dense_with_keys_equal_to_values_equals_packed_residual():
    inputs = _inputs()
    pr = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_residual"))
    pd = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_dense"))
    same = _packed(inputs, inputs["cached_visual_tokens_raw"].clone())
    for mode in _MODES:
        a, b = _run(pr, same, mode), _run(pd, same, mode)
        assert b["routing_key_source"] == "packed_dense"
        assert _assert_same_tree(_strip(a), _strip(b)) > 20, mode


# ------------------- (5) packed_dense: keys drive routing, values drive pooling

def test_packed_dense_routes_on_keys_and_pools_values():
    inputs = _inputs(); K = _keys()
    pd = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_dense"))
    on_keys = _build(_model_args(adapter_dropout=0.0))
    on_vals = _build(_model_args(adapter_dropout=0.0))
    for mode in _MODES:
        od = _run(pd, _packed(inputs, K), mode)
        ok = _run(on_keys, dict(inputs, cached_visual_tokens_raw=K), mode)
        ov = _run(on_vals, inputs, mode)
        R = od["local_routing_matrix"]
        # the router saw adapter(K): same routing as a residual model fed K ...
        assert torch.equal(R, ok["local_routing_matrix"]), mode
        # ... and different routing from the residual model fed V (keys matter)
        assert not torch.allclose(R, ov["local_routing_matrix"]), mode
        # the visual tokens (values) are adapter(V), exactly as in the residual model fed V
        assert torch.equal(od["visual_tokens"], ov["visual_tokens"]), mode
        # slot tokens are pooled from the values with the key-driven routing
        denom = R.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        expect_v = torch.bmm(R.transpose(1, 2), od["visual_tokens"]) / denom
        expect_k = torch.bmm(R.transpose(1, 2), ok["visual_tokens"]) / denom
        got = od["local_semantic_visual_tokens"]
        assert torch.allclose(got, expect_v, atol=1e-6), mode
        assert not torch.allclose(got, expect_k, atol=1e-3), mode


def test_packed_dense_router_cost_gradient_reaches_the_visual_adapter_through_the_keys():
    inputs = _inputs(); K = _keys()
    pd = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_dense"))
    out = _forward(pd, _packed(inputs, K), with_text=True)
    out["local_routing_matrix"].sum().backward()
    g = pd.visual_adapter.fc1.weight.grad
    assert g is not None and float(g.abs().sum()) > 0


# ------------------------------------------------------------ (6) refusals

def test_packed_modes_refuse_unpacked_tokens():
    inputs = _inputs()
    for src in ("packed_residual", "packed_dense"):
        m = _build(_model_args(routing_key_source=src))
        with pytest.raises(ValueError, match="expects packed tokens of width"):
            _forward(m, inputs, with_text=True)


def test_residual_refuses_packed_tokens():
    m = _build(_model_args())
    with pytest.raises(ValueError, match="packed"):
        _forward(m, _packed(_inputs(), _keys()), with_text=True)


def test_packed_modes_refuse_the_live_encoder_path():
    m = _build(_model_args(routing_key_source="packed_dense"))
    with pytest.raises(ValueError, match="needs cached packed tokens"):
        m(pixel_values=torch.randn(_B, 3, 8, 8), part_input_ids=None, part_attention_mask=None,
          return_routing=True, cached_visual_tokens_raw=None, cached_visual_global=None,
          cached_text_part_raw=None, cached_has_text=None)


@pytest.mark.parametrize("over,needle", [
    ({"router_type": "slot"}, "sinkhorn only"),
    ({"router_type": "cross_attn"}, "sinkhorn only"),
    ({"residualize_visual_for_routing": True}, "residualize_visual_for_routing"),
    ({"visual_adapter_after_router": True}, "visual_adapter_after_router"),
    ({"bidirectional_token_prune": True}, "bidirectional_token_prune"),
])
def test_model_constructor_refuses_conflicts(over, needle):
    with pytest.raises(ValueError, match=needle):
        _build(_model_args(routing_key_source="packed_dense", **over))


def test_model_constructor_refuses_an_unknown_value():
    with pytest.raises(ValueError, match="routing_key_source"):
        _build(_model_args(routing_key_source="dense"))


# ------------------------------------------------------------ (7) validator

def test_validator_passes_on_defaults_and_on_packed_modes():
    _validate_routing_key_source_args(_args())
    for src in ("packed_residual", "packed_dense"):
        _validate_routing_key_source_args(_args("--routing_key_source", src))


@pytest.mark.parametrize("argv,needle", [
    (["--router_type", "cross_attn"], "sinkhorn only"),
    (["--router_type", "slot"], "sinkhorn only"),
    (["--residualize_visual_for_routing"], "residualize_visual_for_routing"),
    (["--visual_adapter_after_router"], "visual_adapter_after_router"),
    (["--bidirectional_token_prune"], "bidirectional_token_prune"),
])
def test_validator_refuses_conflicts(argv, needle):
    for src in ("packed_residual", "packed_dense"):
        with pytest.raises(ValueError, match=needle):
            _validate_routing_key_source_args(_args("--routing_key_source", src, *argv))
    # the same flags are fine at the default
    _validate_routing_key_source_args(_args(*argv))


def test_validator_refuses_an_unknown_value_from_a_namespace():
    a = _args(); a.routing_key_source = "dense"
    with pytest.raises(ValueError, match="routing_key_source"):
        _validate_routing_key_source_args(a)


def test_main_calls_the_validator_right_after_the_anchor_validator_and_before_the_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main))
    named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_routing_key_source_args", [])) == 1
    anc = min(named["_validate_anchor_source_args"])
    rks = min(named["_validate_routing_key_source_args"])
    assert anc < rks < min(named["set_random_seed"])
    assert rks < min(named["SigLIP2SemanticOTModel"])
    between = [n for ls in named.values() for n in ls if anc < n < rks]
    assert between == [], between
    _validate_anchor_source_args(_args())
