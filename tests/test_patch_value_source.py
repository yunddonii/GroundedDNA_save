"""(2026-10-09, Stage S1v) --patch_value_source {residual, dense} on a packed [residual | dense] cache.

CPU-only. Real parser, real model (fake CLIP shell, cached path), real trainer validator. No dataset/cache/GPU.

What is pinned:
  (1) parser default "residual", closed choices.
  (2) the default is bit-identical to the Stage S1 model (attribute absent) for packed_residual and packed_dense.
  (3) packed_dense keys + dense values on [V | K] equal an unpacked (residual-mode) model fed K alone: the B1 path on
      the dense tokens, the router reading the values themselves.
  (4) packed_residual keys + dense values on [V | K]: routing equals a residual model fed V (keys = residual half),
      while the visual tokens and the pooled slot tokens come from adapter(K) (values = dense half).
  (5) refusals in the model constructor and in the trainer validator; the output label.
"""
from __future__ import annotations

import pytest
import torch

from config import Config
from train_siglip2 import _validate_routing_key_source_args

from tests.test_train_routing_mode import _assert_same_tree, _build, _inputs, _model_args  # noqa: E402
from tests.test_routing_key_source import _MODES, _keys, _packed, _run  # noqa: E402

LABELS = ("routing_key_source", "patch_value_source")


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _strip(out: dict) -> dict:
    o = dict(out)
    for k in LABELS:
        o.pop(k, None)
    return o


def test_parser_default_is_residual_and_choices_are_closed():
    assert _args().patch_value_source == "residual"
    assert _args("--routing_key_source", "packed_dense", "--patch_value_source", "dense").patch_value_source == "dense"
    with pytest.raises(SystemExit):
        _args("--patch_value_source", "clear")


@pytest.mark.parametrize("src", ["packed_residual", "packed_dense"])
def test_default_values_are_bit_identical_to_the_stage_s1_model(src):
    inputs = _packed(_inputs(), _keys())
    ref = _build(_model_args(adapter_dropout=0.0, routing_key_source=src))
    new = _build(_model_args(adapter_dropout=0.0, routing_key_source=src, patch_value_source="residual"))
    for mode in _MODES:
        a, b = _run(ref, inputs, mode), _run(new, inputs, mode)
        assert b["patch_value_source"] == "residual" and b["routing_key_source"] == src
        assert _assert_same_tree(a, b) > 20, mode


def test_dense_keys_and_dense_values_equal_the_b1_path_on_the_dense_tokens():
    inputs = _inputs(); K = _keys()
    both = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_dense", patch_value_source="dense"))
    plain = _build(_model_args(adapter_dropout=0.0))
    for mode in _MODES:
        a = _run(both, _packed(inputs, K), mode)
        b = _run(plain, dict(inputs, cached_visual_tokens_raw=K), mode)
        assert a["patch_value_source"] == "dense" and a["routing_key_source"] == "packed_dense"
        assert _assert_same_tree(_strip(a), _strip(b)) > 20, mode


def test_residual_keys_with_dense_values_route_on_residual_and_pool_dense():
    inputs = _inputs(); K = _keys()
    mixed = _build(_model_args(adapter_dropout=0.0, routing_key_source="packed_residual", patch_value_source="dense"))
    on_v = _build(_model_args(adapter_dropout=0.0))
    on_k = _build(_model_args(adapter_dropout=0.0))
    for mode in _MODES:
        om = _run(mixed, _packed(inputs, K), mode)
        ov = _run(on_v, inputs, mode)
        ok = _run(on_k, dict(inputs, cached_visual_tokens_raw=K), mode)
        R = om["local_routing_matrix"]
        assert torch.equal(R, ov["local_routing_matrix"]), mode            # keys = residual half (V)
        assert not torch.allclose(R, ok["local_routing_matrix"]), mode
        assert torch.equal(om["visual_tokens"], ok["visual_tokens"]), mode  # values = dense half (K)
        denom = R.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
        expect = torch.bmm(R.transpose(1, 2), om["visual_tokens"]) / denom
        assert torch.allclose(om["local_semantic_visual_tokens"], expect, atol=1e-6), mode


def test_model_refuses_dense_values_without_a_packed_cache():
    with pytest.raises(ValueError, match="patch_value_source dense needs a packed cache"):
        _build(_model_args(patch_value_source="dense"))


def test_model_refuses_an_unknown_value():
    with pytest.raises(ValueError, match="patch_value_source must be"):
        _build(_model_args(routing_key_source="packed_dense", patch_value_source="clear"))


def test_validator_passes_packed_combinations_and_refuses_the_rest():
    for src in ("packed_residual", "packed_dense"):
        for pvs in ("residual", "dense"):
            _validate_routing_key_source_args(_args("--routing_key_source", src, "--patch_value_source", pvs))
    _validate_routing_key_source_args(_args())
    with pytest.raises(ValueError, match="patch_value_source dense needs"):
        _validate_routing_key_source_args(_args("--patch_value_source", "dense"))
    a = _args("--routing_key_source", "packed_dense"); a.patch_value_source = "clear"
    with pytest.raises(ValueError, match="patch_value_source must be"):
        _validate_routing_key_source_args(a)
