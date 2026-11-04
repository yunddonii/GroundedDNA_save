"""(2026-11-01, DW) --ema_writer {caption, notext}: the local slots' EMA statistics come from a caption-free prepass of the same view.

CPU-only tests on the real SemanticCodebookQuantizer, the real SigLIP2SemanticOTModel (fake CLIP shell, cached-feature path) and the real
trainer helpers / validator. What is pinned:
  (1) parser default 'caption'; the validator passes the default and refuses mixed writers / transformed quantizer inputs;
  (2) with the one-shot input the teacher's read (indices, quantized tokens, distances) is unchanged, the global slot's update is unchanged,
      and the local slots are updated exactly as _ema_update on the caption-free tokens with their own pre-update assignment;
  (3) the one-shot is consumed by a non-writing call too, never leaks, refuses a wrong shape and an assignment override;
  (4) dead-code revival of local slots draws from the caption-free tokens;
  (5) the prepass changes no parameter, buffer, mode or RNG state and carries no gradient; inside a caption-routed forward the image VQ
      (first quantizer call) consumes the one-shot before the text VQ; the writer context clears it even when the forward raises.
"""
from __future__ import annotations

import copy

import pytest
import torch

import model_siglip2 as model_module
import train_siglip2
from config import Config
from model_siglip2 import SemanticCodebookQuantizer
from train_siglip2 import _dw_local_tokens, _dw_writer, _validate_ema_writer_args
from test_train_routing_mode import _B, _build, _forward, _inputs, _model_args

M, K, D = 5, 4, 6


def _quantizer(revive=False):
    torch.manual_seed(0)
    q = SemanticCodebookQuantizer(num_codebooks=M, codebook_size=K, d_model=D, update_mode="ema", revive_dead=revive, revive_every=1)
    return q.train()


def _tokens(seed, b=8):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, M, D, generator=g), torch.randn(b, M - 1, D, generator=g)


def test_parser_default_is_caption_and_choices_are_closed():
    assert Config.build_parser().parse_args([]).ema_writer == "caption"
    assert Config.build_parser().parse_args(["--ema_writer", "notext"]).ema_writer == "notext"
    with pytest.raises(SystemExit):
        Config.build_parser().parse_args(["--ema_writer", "both"])


def test_validator_passes_default_and_v6_like_notext():
    _validate_ema_writer_args(Config.build_parser().parse_args([]))
    _validate_ema_writer_args(Config.build_parser().parse_args(["--ema_writer", "notext"]))


@pytest.mark.parametrize("argv, needle", [
    (["--lambda_path_consistency", "0.1", "--text_dropout_p", "0.5"], "path consistency"),
    (["--text_code_kl_path", "notext"], "text_code_kl_path"),
    (["--cibhash_path", "both"], "cibhash_path"),
    (["--share_codebook"], "share_codebook"),
    (["--codebook_update", "gradient"], "codebook_update"),
])
def test_validator_refuses_mixed_writers_and_transformed_inputs(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_ema_writer_args(Config.build_parser().parse_args(["--ema_writer", "notext"] + argv))


def test_teacher_read_and_global_update_unchanged_locals_follow_the_caption_free_tokens():
    z, loc = _tokens(1)
    q_ref, q_dw = _quantizer(), _quantizer()
    assert torch.equal(q_ref.codebooks, q_dw.codebooks)
    pre = q_dw.get_effective_codebooks().detach().clone(); act = q_dw.get_effective_active_mask().clone()
    o_ref = q_ref(z)
    q_dw._ema_local_input = loc
    o_dw = q_dw(z)
    for k in ("codebook_indices", "quantized_tokens_raw", "codebook_distances"):
        assert torch.equal(o_ref[k], o_dw[k]), k                              # the teacher's read is untouched
    assert q_dw._ema_local_input is None                                      # consumed
    assert torch.equal(q_ref.codebooks[0], q_dw.codebooks[0])                 # global slot: same input, same update
    # hand reference: _ema_update on [teacher global ; caption-free locals] with the locals' own pre-update assignment
    q_hand = _quantizer()
    d = ((loc.unsqueeze(2) - pre[1:].unsqueeze(0)) ** 2).sum(-1); assert act.all()
    z_hand = torch.cat([z[:, :1], loc], 1); idx_hand = torch.cat([o_ref["codebook_indices"][:, :1], d.argmin(-1)], 1)
    q_hand._ema_update(z_hand, idx_hand)
    assert torch.equal(q_hand.codebooks, q_dw.codebooks) and torch.equal(q_hand.cluster_size, q_dw.cluster_size)
    assert not torch.equal(q_ref.codebooks[1:], q_dw.codebooks[1:])          # the locals really changed source


def test_one_shot_is_consumed_by_a_non_writing_call_and_does_not_leak():
    z, loc = _tokens(2)
    q = _quantizer().eval(); before = q.codebooks.clone()
    q._ema_local_input = loc; q(z)
    assert q._ema_local_input is None and torch.equal(before, q.codebooks)
    q.train(); q_ref = _quantizer(); q(z); q_ref(z)
    assert torch.equal(q.codebooks, q_ref.codebooks)                         # next writing call: default behaviour


def test_wrong_shape_and_assignment_override_are_refused():
    z, loc = _tokens(3)
    q = _quantizer(); q._ema_local_input = loc[:, :2]
    with pytest.raises(ValueError, match="M-1"):
        q(z)
    q = _quantizer(); q._ema_local_input = loc; q._ema_assign_override = torch.zeros(z.shape[0], M, dtype=torch.long)
    with pytest.raises(RuntimeError, match="assignment override"):
        q(z)


def test_local_revival_draws_from_the_caption_free_tokens():
    z, loc = _tokens(4, b=16)
    q = _quantizer(revive=True)
    q.cluster_size[1:, 0] = 1e-9                                            # codeword 0 of every local slot is dead
    q._revive_step.fill_(1)                                                  # next writing call revives (step > 1)
    q.codebooks[1:, 0] = 1e6; q.embed_avg[1:, 0] = 1e6                       # far away: never assigned, stays dead
    q._ema_local_input = loc; q(z)
    for m in range(1, M):
        revived = q.codebooks[m, 0]
        assert any(torch.allclose(revived, loc[b, m - 1], atol=1e-5) for b in range(loc.shape[0])), m
        assert not any(torch.allclose(revived, z[b, m], atol=1e-5) for b in range(z.shape[0])), m


def _ema_model():
    return _build(_model_args(codebook_update="ema", codebook_revive=False))


def test_prepass_changes_no_state_and_carries_no_gradient():
    model = _ema_model(); x = _inputs()
    sd = {k: v.clone() for k, v in model.state_dict().items()}; rng = torch.get_rng_state(); mode = model.training
    loc = _dw_local_tokens(model, x["cached_visual_tokens_raw"], x["cached_visual_global"])
    assert loc.shape == (_B, model.quantizer.num_codebooks - 1, model.quantizer.d_model) and not loc.requires_grad
    assert all(torch.equal(sd[k], v) for k, v in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state()) and model.training == mode and model.quantizer._ema_skip_once is False


def test_image_vq_consumes_the_one_shot_before_the_text_vq_and_the_context_clears_on_error():
    model = _ema_model(); x = _inputs(); seen = []
    orig = model.quantizer.forward

    def spy(z):
        seen.append(getattr(model.quantizer, "_ema_local_input", None) is not None)
        return orig(z)
    model.quantizer.forward = spy
    with _dw_writer(model, True, x["cached_visual_tokens_raw"], x["cached_visual_global"]):
        _forward(model, x, with_text=True)
    # call 0 = the prepass itself (one-shot not yet set); call 1 = the caption-routed forward's image VQ (consumes it);
    # later calls = that forward's text VQ (must not see it)
    assert len(seen) >= 3 and seen[0] is False and seen[1] is True and not any(seen[2:]), seen
    assert model.quantizer._ema_local_input is None
    with pytest.raises(ZeroDivisionError):
        with _dw_writer(model, True, x["cached_visual_tokens_raw"], x["cached_visual_global"]):
            1 / 0
    assert model.quantizer._ema_local_input is None                          # cleared on an exception


def test_inactive_context_sets_nothing():
    model = _ema_model(); x = _inputs()
    with _dw_writer(model, False, x["cached_visual_tokens_raw"], x["cached_visual_global"]):
        assert getattr(model.quantizer, "_ema_local_input", None) is None


def test_main_calls_the_validator_before_the_seed():
    import ast, inspect
    src = inspect.getsource(train_siglip2.main); tree = ast.parse(src)
    calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "_validate_ema_writer_args" in calls
    assert src.index("_validate_ema_writer_args(args)") < src.index("set_random_seed")
