"""(2026-11-25, stage BB D-b; audit_BB_Db_design_builderprep B1 / B2) The text suffix against HF's own CLIP text forward, on a tiny RANDOM
CLIP (CPU; no real weights or data): P0a (suffix of the full-64 prefix = projected pooler output = get_text_features), P0b (first 16
positions = full 64 when eos < 16), the causal sentinel and its BIDIRECTIONAL negative control (attention_mask=None AND
is_causal=False), why the weaker "controls" are not ones, EOS misalignment, and the fp16 storage round trip."""
import os, sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tp_fixtures as FX  # noqa: E402

B = FX.builder()
LENGTHS = [0, 1, 3, 6, 9, 13, 14, 2]                    # eos = k + 1: 1 .. 15 (< 16)


def _inputs():
    ids, att, _ = FX.tokens(LENGTHS)
    return torch.from_numpy(ids), torch.from_numpy(att), torch.from_numpy(att.sum(-1) - 1)


@pytest.fixture(scope="module", params=["sdpa", "eager"])
def setup(request):
    m = FX.tiny_clip(request.param); ids, att, eos = _inputs()
    with torch.no_grad():
        h10, ref = B.forward_full(m, ids, att)
    return request.param, m, ids, att, eos, h10, ref


def test_reference_is_get_text_features(setup):
    impl, m, ids, att, eos, h10, ref = setup
    assert m.text_model.config._attn_implementation == impl and m.text_model.eos_token_id == 2   # legacy argmax pooling branch
    with torch.no_grad():
        g = m.get_text_features(input_ids=ids, attention_mask=att)
    g = g if isinstance(g, torch.Tensor) else g.pooler_output
    assert torch.equal(g, ref)


def test_p0a_suffix_of_full_prefix_reproduces_the_forward(setup):
    impl, m, ids, att, eos, h10, ref = setup
    with torch.no_grad():
        out = B.text_suffix(m.text_model, m.text_projection, h10, att, eos)
    assert (out - ref).abs().max() < 1e-5


def test_p0b_first_16_positions_equal_full_64(setup):
    impl, m, ids, att, eos, h10, ref = setup
    with torch.no_grad():
        full = B.text_suffix(m.text_model, m.text_projection, h10, att, eos)
        cut = B.text_suffix(m.text_model, m.text_projection, h10[:, :16].contiguous(), att[:, :16].contiguous(), eos)
    assert (cut - full).abs().max() < 1e-5


def test_bidirectional_control_does_not_reproduce_the_forward(setup):
    impl, m, ids, att, eos, h10, ref = setup
    with torch.no_grad():
        bad = B.text_suffix(m.text_model, m.text_projection, h10, att, eos, mode="bidirectional")
    assert (bad - ref).abs().max() > 1e-3


def test_sentinel_causal_unchanged_bidirectional_changed(setup):
    impl, m, ids, att, eos, h10, ref = setup
    s = B.causal_sentinel(m.text_model, m.text_projection, h10[:, :16].contiguous(), att[:, :16].contiguous(), eos, torch.Generator().manual_seed(0))
    assert s["sequences"] == int((eos >= 2).sum())
    assert s["causal_prefix_maxabs"] < B.SENT_SAME and s["causal_no_padding_prefix_maxabs"] < B.SENT_SAME
    assert s["bidirectional_prefix_maxabs"] > B.SENT_DIFF


def test_weaker_controls_are_not_negative_controls(setup):
    """B1: attention_mask=None with is_causal=True is causal again under SDPA (but bidirectional under eager); dropping only the padding
    mask leaves the EOS pooled value unchanged for a contiguous prefix."""
    impl, m, ids, att, eos, h10, ref = setup
    s = B.causal_sentinel(m.text_model, m.text_projection, h10[:, :16].contiguous(), att[:, :16].contiguous(), eos, torch.Generator().manual_seed(0))
    assert s["causal_no_padding_pooled_vs_causal_maxabs"] < 1e-5
    if impl == "sdpa":
        assert s["mask_none_is_causal_true_prefix_maxabs"] < B.SENT_SAME
    else:
        assert s["mask_none_is_causal_true_prefix_maxabs"] > B.SENT_DIFF


def test_gate_fails_on_a_bidirectional_sentinel():
    st = B.new_stats(); st["t0_pass"] = True; st["p0a_max"] = st["p0b_max"] = st["p0_gtf_max"] = 1e-7; st["rows_done"] = 1
    B.update_p1(st, 0, torch.ones(4), torch.zeros(4), torch.ones(4))
    st["sentinel"] = {"sequences": 3, "causal_prefix_maxabs": 0.0, "bidirectional_prefix_maxabs": 0.5}
    assert B.gate(st, 1)["pass"]
    st["sentinel"] = {"sequences": 3, "causal_prefix_maxabs": 0.2, "bidirectional_prefix_maxabs": 0.5}   # "causal" path saw the future
    assert not B.gate(st, 1)["PC_pass"]
    st["sentinel"] = {"sequences": 3, "causal_prefix_maxabs": 0.0, "bidirectional_prefix_maxabs": 0.0}   # control cannot fail -> not a control
    assert not B.gate(st, 1)["PC_pass"]
    st["sentinel"] = {"sequences": 0}
    assert not B.gate(st, 1)["PC_pass"]


@pytest.mark.parametrize("shift", [1, -1])
def test_eos_misalignment_changes_the_pooled_feature(setup, shift):
    """Targeted: gathering one position off the EOS gives a different feature (the token checks reject such an eos before this)."""
    impl, m, ids, att, eos, h10, ref = setup
    sel = eos >= 2
    with torch.no_grad():
        off = B.text_suffix(m.text_model, m.text_projection, h10[sel], att[sel], (eos[sel] + shift).clamp(0, 63))
    assert (off - ref[sel]).abs().max(-1).values.min() > 1e-3


def test_fp16_storage_round_trip_keeps_direction(setup):
    impl, m, ids, att, eos, h10, ref = setup
    with torch.no_grad():
        rec = B.text_suffix(m.text_model, m.text_projection, h10[:, :16].half().float(), att[:, :16].contiguous(), eos)
    assert F.cosine_similarity(rec, ref, dim=-1).min() > 0.999


def test_mask_info_records_the_mask_actually_built(setup):
    impl, m, ids, att, eos, h10, ref = setup
    mi = B.mask_info(m.text_model, h10[:, :16], att[:, :16])
    assert mi["attn_implementation"] == impl and mi["block_is_causal_attribute"] is False and mi["call_is_causal"] is True
    assert mi["mask_shape"] == [len(LENGTHS), 1, 16, 16]                # padded rows exist, so a 4-D mask is built


def test_text_suffix_reference_counts():
    m = FX.tiny_clip("sdpa"); r = B.text_suffix_reference(m)
    assert r["tensors"] == 32 + 2 + 1 and len(r["sha256_fp32"]) == 64
    m2 = FX.tiny_clip("sdpa", seed=1)
    assert B.text_suffix_reference(m2)["sha256_fp32"] != r["sha256_fp32"]


def test_real_clip_text_block_parameter_count():
    """6,304,768 for two CLIP ViT-B/16 text blocks (hidden 512, MLP 2048), computed from the layer shapes, no weights."""
    from transformers import CLIPTextConfig
    from transformers.models.clip.modeling_clip import CLIPEncoderLayer
    cfg = CLIPTextConfig(hidden_size=512, intermediate_size=2048, num_attention_heads=8)
    assert sum(p.numel() for _ in range(2) for p in CLIPEncoderLayer(cfg).parameters()) == 6_304_768
