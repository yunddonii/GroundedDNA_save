"""(2026-10-21, text-path addendum R) --text_adapter_form clip_adapter: CLIP-Adapter-style per-slot text adapters.

CPU only. Real parser, real model (fake CLIP shell, cached path).

Pinned:
  (1) parser defaults: form 'mlp', bottleneck 128, alpha .2;
  (2) the explicit default form is bit-identical to the legacy model (every parameter and every forward output);
  (3) the arm consumes the global RNG exactly like the default: the RNG state after construction and every parameter outside
      text_adapter are identical, so arm and base stay paired by seed;
  (4) y = P((1 - alpha) x + alpha up(gelu(down(x)))) by hand; at initialisation up = 0, so y = P((1 - alpha) x);
  (5) one projection module shared by every slot (counted once), per-slot bottlenecks separate, gradients reach the right modules;
  (6) refusals: no per-slot adapters, linear adapters, a text hidden-dim override, alpha outside (0, 1], bottleneck < 1, unknown form;
  (7) a state-dict round trip keeps outputs and the sharing;
  (8) caption-free (deployment) forwards of a fresh arm model equal the default model's: the change is confined to the text path.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import model_siglip2 as MS
from config import Config
from models.adapters import ClipStyleTextAdapter, TextAdapter, build_clip_style_text_adapters

from tests.test_train_routing_mode import _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

_S = 1 + MS.NUM_LOCAL_PARTS


def _m(**kw):
    base = dict(per_slot_text_adapter=True, adapter_type="mlp", axis_center="anchors")
    base.update(kw)
    return _model_args(**base)


def _arm(**kw):
    return _m(text_adapter_form="clip_adapter", text_adapter_bottleneck=3, text_adapter_alpha=0.2, **kw)


# ------------------------------------------------------------------ (1)
def test_parser_defaults():
    a = Config.build_parser().parse_args([])
    assert (a.text_adapter_form, a.text_adapter_bottleneck, a.text_adapter_alpha) == ("mlp", 128, 0.2)


# ------------------------------------------------------------------ (2)
def test_explicit_default_form_is_bit_identical():
    m0 = _build(_m(), seed=0); m1 = _build(_m(text_adapter_form="mlp"), seed=0)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    assert set(sd0) == set(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
    assert all(isinstance(m, TextAdapter) for m in m1.text_adapter)
    inp = _inputs()
    o0, o1 = _forward(m0, inp, with_text=True), _forward(m1, inp, with_text=True)
    assert sum(_assert_same_tree(o0[k], o1[k], k) for k in o0) > 20


# ------------------------------------------------------------------ (3)
def test_arm_consumes_the_global_rng_like_the_default():
    torch.manual_seed(0); _ = _build(_m(), seed=0); s0 = torch.get_rng_state()
    torch.manual_seed(0); _ = _build(_arm(), seed=0); s1 = torch.get_rng_state()
    assert torch.equal(s0, s1)
    m0, m1 = _build(_m(), seed=0), _build(_arm(), seed=0)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    other = [k for k in sd0 if not k.startswith("text_adapter.")]
    assert len(other) > 20
    assert all(k in sd1 and torch.equal(sd0[k], sd1[k]) for k in other)
    assert all(isinstance(m, ClipStyleTextAdapter) for m in m1.text_adapter)


# ------------------------------------------------------------------ (4)
def test_output_matches_hand_computation_and_starts_linear():
    torch.manual_seed(1)
    ad = build_clip_style_text_adapters(_S, in_dim=5, out_dim=7, bottleneck=3, alpha=0.25)
    x = torch.randn(4, 5)
    a = ad[2]
    assert torch.count_nonzero(a.up.weight) == 0 and torch.count_nonzero(a.up.bias) == 0
    assert torch.allclose(a(x), a.proj(0.75 * x), atol=1e-6)
    with torch.no_grad():
        a.up.weight.normal_(); a.up.bias.normal_()
    ref = a.proj(0.75 * x + 0.25 * (F.gelu(x @ a.down.weight.T + a.down.bias) @ a.up.weight.T + a.up.bias))
    assert torch.allclose(a(x), ref, atol=1e-5)
    assert not torch.allclose(a(x), a.proj(0.75 * x), atol=1e-4)


# ------------------------------------------------------------------ (5)
def test_projection_is_shared_and_gradients_reach_the_right_modules():
    m = _build(_arm(), seed=0)
    ta = m.text_adapter
    assert len(ta) == _S and all(ta[i].proj is ta[0].proj for i in range(_S))
    assert len({id(ta[i].down) for i in range(_S)}) == _S
    n_proj = sum(p.numel() for p in ta[0].proj.parameters())
    n_a = sum(p.numel() for p in ta[0].down.parameters()) + sum(p.numel() for p in ta[0].up.parameters())
    assert sum(p.numel() for p in ta.parameters()) == n_proj + _S * n_a
    x = torch.randn(4, ta[0].in_dim)
    ta[1](x).pow(2).sum().backward()
    assert ta[0].proj.weight.grad is not None and ta[0].proj.weight.grad.abs().sum() > 0
    assert ta[1].up.weight.grad is not None and ta[1].up.weight.grad.abs().sum() > 0
    assert ta[2].up.weight.grad is None and ta[2].down.weight.grad is None


# ------------------------------------------------------------------ (6)
@pytest.mark.parametrize("kw,msg", [
    (dict(per_slot_text_adapter=False), "requires --per_slot_text_adapter"),
    (dict(adapter_type="linear"), "requires --per_slot_text_adapter"),
    (dict(text_adapter_hidden_dim=8), "requires --per_slot_text_adapter"),
])
def test_incompatible_options_are_refused(kw, msg):
    base = _arm(); [setattr(base, k, v) for k, v in kw.items()]
    with pytest.raises(ValueError, match=msg):
        _build(base, seed=0)


@pytest.mark.parametrize("alpha,b,msg", [(0.0, 3, "alpha"), (1.5, 3, "alpha"), (0.2, 0, "bottleneck")])
def test_bad_alpha_or_bottleneck_is_refused(alpha, b, msg):
    with pytest.raises(ValueError, match=msg):
        _build(_m(text_adapter_form="clip_adapter", text_adapter_bottleneck=b, text_adapter_alpha=alpha), seed=0)


def test_unknown_form_is_refused():
    with pytest.raises(ValueError, match="text_adapter_form"):
        _build(_m(text_adapter_form="bogus"), seed=0)


# ------------------------------------------------------------------ (7)
def test_state_dict_round_trip_keeps_outputs_and_sharing():
    a = _build(_arm(), seed=0)
    with torch.no_grad():
        for p in a.text_adapter.parameters():
            p.add_(0.01 * torch.randn_like(p))
    b = _build(_arm(), seed=5)
    b.load_state_dict(a.state_dict())
    assert all(b.text_adapter[i].proj is b.text_adapter[0].proj for i in range(_S))
    x = torch.randn(3, a.text_adapter[0].in_dim)
    assert all(torch.equal(a.text_adapter[i](x), b.text_adapter[i](x)) for i in range(_S))


# ------------------------------------------------------------------ (8)
def test_caption_free_forward_equals_the_default_model():
    m0, m1 = _build(_m(), seed=0), _build(_arm(), seed=0)
    inp = _inputs()
    o0, o1 = _forward(m0, inp, with_text=False), _forward(m1, inp, with_text=False)
    for k in ("codebook_indices", "base_indices_per_codebook", "quantized_tokens"):
        assert torch.equal(o0[k], o1[k]), k
    t0, t1 = _forward(m0, inp, with_text=True), _forward(m1, inp, with_text=True)
    assert not torch.allclose(t0["text_part_tokens"], t1["text_part_tokens"])


# ------------------------------------------------------------------ (9) addendum R2: per-slot projections
def test_parser_default_projection_is_shared():
    assert Config.build_parser().parse_args([]).text_adapter_proj == "shared"


def test_explicit_shared_projection_is_bit_identical_to_addendum_r():
    a = _build(_arm(), seed=0); b = _build(_arm(text_adapter_proj="shared"), seed=0)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_per_slot_projections_are_separate_and_paired_by_seed():
    m = _build(_arm(text_adapter_proj="per_slot"), seed=0)
    ta = m.text_adapter
    assert len({id(ta[i].proj) for i in range(_S)}) == _S
    n_proj = sum(p.numel() for p in ta[0].proj.parameters())
    n_a = sum(p.numel() for p in ta[0].down.parameters()) + sum(p.numel() for p in ta[0].up.parameters())
    assert sum(p.numel() for p in ta.parameters()) == _S * (n_proj + n_a)
    x = torch.randn(3, ta[0].in_dim)
    assert not torch.allclose(ta[1](x), ta[2](x))
    torch.manual_seed(0); _ = _build(_m(), seed=0); s0 = torch.get_rng_state()
    torch.manual_seed(0); _ = _build(_arm(text_adapter_proj="per_slot"), seed=0); s1 = torch.get_rng_state()
    assert torch.equal(s0, s1)
    sd0, sd1 = _build(_m(), seed=0).state_dict(), m.state_dict()
    other = [k for k in sd0 if not k.startswith("text_adapter.")]
    assert all(torch.equal(sd0[k], sd1[k]) for k in other)
    ta[3](x).pow(2).sum().backward()
    assert ta[3].proj.weight.grad is not None and ta[2].proj.weight.grad is None


def test_per_slot_projection_needs_the_clip_adapter_form():
    with pytest.raises(ValueError, match="text_adapter_proj per_slot needs"):
        _build(_m(text_adapter_proj="per_slot"), seed=0)
    with pytest.raises(ValueError, match="text_adapter_proj must be"):
        _build(_arm(text_adapter_proj="bogus"), seed=0)
