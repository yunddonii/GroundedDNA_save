"""(2026-10-16, Stage PD addendum N) --text_slot_permutation: the axis-permutation control.

CPU only. Real parser, real model (fake CLIP shell, cached path).

Pinned:
  (1) parser default '' -> no permutation;
  (2) the identity permutation is bit-identical to the default model (every output leaf);
  (3) a permutation equals the default model fed the caption tensor with its LOCAL slots reordered (slot 0 unchanged),
      for the plain model and for the model with the PD student (teacher anchors follow the permutation);
  (4) caption-free forwards (deployment) are unchanged by the permutation;
  (5) refusals: malformed / non-permutation strings, incompatible options, the live tokenizer path.
"""
from __future__ import annotations

import pytest
import torch

import model_siglip2 as MS
from config import Config

from tests.test_train_routing_mode import _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

_L = MS.NUM_LOCAL_PARTS
_CYC = "1,2,3,0"


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _m(**kw):
    base = dict(axis_center="anchors", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95)
    base.update(kw)
    return _model_args(**base)


def _permuted_inputs(inp, perm):
    out = dict(inp)
    idx = [0] + [1 + p for p in perm]
    out["cached_text_part_raw"] = inp["cached_text_part_raw"][:, idx]
    return out


# ------------------------------------------------------------------ (1)
def test_parser_default_is_off():
    assert _args().text_slot_permutation == ""
    assert _build(_m(), seed=0).text_slot_perm is None
    assert _build(_m(text_slot_permutation=_CYC), seed=0).text_slot_perm == [1, 2, 3, 0]


# ------------------------------------------------------------------ (2)
def test_identity_permutation_is_bit_identical():
    m0 = _build(_m(), seed=0); m1 = _build(_m(text_slot_permutation="0,1,2,3"), seed=0)
    inp = _inputs()
    o0, o1 = _forward(m0, inp, with_text=True), _forward(m1, inp, with_text=True)
    n = sum(_assert_same_tree(o0[k], o1[k], k) for k in o0)
    assert n > 20


# ------------------------------------------------------------------ (3)
@pytest.mark.parametrize("student", [False, True])
def test_permutation_equals_reordered_captions(student):
    kw = dict(free_router="anchors") if student else {}
    m0 = _build(_m(**kw), seed=0); m1 = _build(_m(text_slot_permutation=_CYC, **kw), seed=0)
    inp = _inputs()
    o1 = _forward(m1, inp, with_text=True)
    o0 = _forward(m0, _permuted_inputs(inp, [1, 2, 3, 0]), with_text=True)
    n = sum(_assert_same_tree(o0[k], o1[k], k) for k in o0)
    assert n > 20
    o_plain = _forward(m0, inp, with_text=True)               # the permutation actually changes the caption-routed forward
    assert not torch.equal(o_plain["local_routing_matrix"], o1["local_routing_matrix"])
    if student:
        assert o1["free_teacher_anchors"] is not None
        assert torch.equal(o1["free_teacher_anchors"], o0["free_teacher_anchors"])


# ------------------------------------------------------------------ (4)
def test_caption_free_forward_is_unchanged():
    m0 = _build(_m(), seed=0).eval(); m1 = _build(_m(text_slot_permutation=_CYC), seed=0).eval()
    inp = _inputs()
    o0, o1 = _forward(m0, inp, with_text=False), _forward(m1, inp, with_text=False)
    n = sum(_assert_same_tree(o0[k], o1[k], k) for k in o0)
    assert n > 20


# ------------------------------------------------------------------ (5)
@pytest.mark.parametrize("spec,match", [
    ("1,2,3", "permutation of 0..3"),
    ("1,1,2,3", "permutation of 0..3"),
    ("a,b,c,d", "comma-separated integers"),
    ("0,1,2,4", "permutation of 0..3"),
])
def test_malformed_permutations_are_refused(spec, match):
    with pytest.raises(ValueError, match=match):
        _build(_m(text_slot_permutation=spec), seed=0)


@pytest.mark.parametrize("kw,match", [
    (dict(disable_text_supervision=True), "disable_text_supervision"),
    (dict(anchor_source="memory"), "anchor_source"),
    (dict(concept_label_ema=True), "concept_label_ema"),
])
def test_incompatible_options_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        _build(_m(text_slot_permutation=_CYC, **kw), seed=0)


def test_live_tokenizer_path_is_refused():
    m1 = _build(_m(text_slot_permutation=_CYC), seed=0)
    inp = _inputs()
    with pytest.raises(ValueError, match="cached caption path"):
        m1(pixel_values=None, part_input_ids=torch.zeros(2, _L + 1, 4, dtype=torch.long), part_attention_mask=None,
           return_routing=True, cached_visual_tokens_raw=inp["cached_visual_tokens_raw"], cached_visual_global=inp["cached_visual_global"],
           cached_text_part_raw=None, cached_has_text=None)
