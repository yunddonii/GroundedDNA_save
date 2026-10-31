"""(2026-10-22, stage V6 addendum Y: D1 + D2) --anchor_ss_source free_router: student-routed scheduled sampling.

CPU only. Real parser, real model (fake CLIP shell, cached path), real loss.

Pinned:
  (1) parser default 'image', refused value;
  (2) --anchor_ss_source free_router with p = 0 is identical to the default model (every output, global RNG state);
  (3) p = 1, training: the router is fed the student's anchors (detached) on every row; plan distillation is empty and its agreement
      diagnostic is NaN; anchor distillation still targets the caption anchors (= the p = 0 teacher anchors);
  (4) 0 < p < 1: exactly the rows drawn from the dedicated generator are student-routed, the global RNG is untouched;
  (5) eval forwards never swap; a model without a student ignores the source;
  (6) D2: the EMA codebook update consumes the student-routed tokens (its input and the codebook state differ from the p = 0 forward);
  (7) plan distillation over a mixed batch equals the hand computation over the caption-routed rows only;
  (8) trainer validator refusals / acceptances; the loss column exists only with the source on.
"""
from __future__ import annotations

import pytest
import torch

import model_siglip2 as MS
import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_anchor_source_args

from tests.test_train_routing_mode import _B, _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

_L = MS.NUM_LOCAL_PARTS


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    base = dict(axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                free_router="anchors")
    base.update(kw)
    return _model_args(**base)


def _crit(*argv):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *argv))


def _record_router(model):
    calls = []
    orig = model.router.forward

    def rec(**kw):
        calls.append(kw)
        return orig(**kw)
    model.router.forward = rec
    return calls


def _student_model(p, seed=0, gen_seed=None, **kw):
    m = _build(_margs(anchor_ss_source="free_router", **kw), seed=seed)
    g = torch.Generator().manual_seed(gen_seed) if gen_seed is not None else None
    m.set_anchor_ss(p, g)
    return m


# ------------------------------------------------------------------ (1)
def test_parser_default_and_choices():
    assert _args().anchor_ss_source == "image"
    assert _args("--anchor_ss_source", "free_router").anchor_ss_source == "free_router"
    with pytest.raises(SystemExit):
        _args("--anchor_ss_source", "teacher")


# ------------------------------------------------------------------ (2)
def test_p_zero_is_identical_to_the_default_model():
    m0 = _build(_margs(), seed=0)
    m1 = _student_model(0.0, gen_seed=5)
    torch.manual_seed(11); o0 = _forward(m0, _inputs(), with_text=True); s0 = torch.get_rng_state()
    torch.manual_seed(11); o1 = _forward(m1, _inputs(), with_text=True); s1 = torch.get_rng_state()
    assert torch.equal(s0, s1)
    assert o1["student_routed_mask"] is None
    assert sum(_assert_same_tree(o0[k], o1[k], k) for k in o0) > 20


# ------------------------------------------------------------------ (3)
def test_p_one_routes_every_row_with_the_student_and_keeps_the_caption_teacher():
    m0 = _build(_margs(), seed=0); o0 = _forward(m0, _inputs(), with_text=True)
    m1 = _student_model(1.0)
    calls = _record_router(m1)
    out = _forward(m1, _inputs(), with_text=True)
    assert bool(out["student_routed_mask"].all())
    assert torch.equal(calls[0]["text_part_tokens"], out["free_anchor_tokens"].detach())
    out["semantic_visual_tokens"].float().pow(2).sum().backward()                    # routing path only: no grad reaches the student
    assert all(q.grad is None or float(q.grad.abs().sum()) == 0.0 for q in m1.free_router.parameters())
    assert torch.equal(out["free_teacher_anchors"], o0["free_teacher_anchors"])        # caption anchors, not the student's
    assert not torch.allclose(out["free_teacher_anchors"], out["free_anchor_tokens"].detach())
    assert bool(torch.isnan(out["free_plan_agree"]).all())
    res = _crit("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--lambda_anchor_distill", "1.0")(
        outputs=out, outputs_notext=None, epoch=0)
    assert float(res["loss_plan_distill"]) == 0.0 and float(res["loss_anchor_distill"]) > 0.0
    assert float(res["student_routed_frac"]) == 1.0


# ------------------------------------------------------------------ (4)
def test_partial_p_swaps_exactly_the_drawn_rows_and_leaves_the_global_rng_alone():
    p = 0.5
    ref = torch.rand((_B,), generator=torch.Generator().manual_seed(7)) < p
    assert 0 < int(ref.sum()) < _B, "pick a generator seed that gives a mixed batch"
    m0 = _student_model(0.0); torch.manual_seed(3); c0 = _record_router(m0); _forward(m0, _inputs(), with_text=True); s0 = torch.get_rng_state()
    m1 = _student_model(p, gen_seed=7); torch.manual_seed(3); c1 = _record_router(m1)
    out = _forward(m1, _inputs(), with_text=True); s1 = torch.get_rng_state()
    assert torch.equal(s0, s1)
    assert torch.equal(out["student_routed_mask"].cpu(), ref)
    fa = out["free_anchor_tokens"].detach()
    for b in range(_B):
        want = fa[b] if bool(ref[b]) else c0[0]["text_part_tokens"][b]
        assert torch.equal(c1[0]["text_part_tokens"][b], want), b
    agree = out["free_plan_agree"]
    assert bool(torch.isnan(agree[ref]).all()) and bool(torch.isfinite(agree[~ref]).all())


# ------------------------------------------------------------------ (5)
def test_eval_never_swaps_and_a_model_without_a_student_ignores_the_source():
    m1 = _student_model(1.0).eval()
    assert _forward(m1, _inputs(), with_text=True)["student_routed_mask"] is None
    m2 = _build(_margs(free_router="none", anchor_ss_source="free_router"), seed=0); m2.set_anchor_ss(1.0)
    m3 = _build(_margs(free_router="none"), seed=0)
    o2, o3 = _forward(m2, _inputs(), with_text=True), _forward(m3, _inputs(), with_text=True)
    assert o2["student_routed_mask"] is None
    assert sum(_assert_same_tree(o3[k], o2[k], k) for k in o3 if k != "anchor_ss_p") > 20   # anchor_ss_p only echoes the setter


# ------------------------------------------------------------------ (6) D2
def test_the_ema_codebook_update_consumes_the_student_routed_tokens():
    seen = {}
    def spy(model, key):
        q = model.quantizer; orig = q._ema_update
        def rec(z, idx):
            seen[key] = z.detach().clone(); return orig(z, idx)
        q._ema_update = rec
    m0 = _student_model(0.0, codebook_update="ema"); m1 = _student_model(1.0, codebook_update="ema")
    spy(m0, "p0"); spy(m1, "p1")
    o0 = _forward(m0, _inputs(), with_text=True); o1 = _forward(m1, _inputs(), with_text=True)
    assert "p0" in seen and "p1" in seen
    assert torch.equal(seen["p1"], o1["semantic_visual_tokens"].detach())
    assert not torch.allclose(seen["p0"], seen["p1"])
    b0 = {k: v for k, v in m0.quantizer.state_dict().items()}; b1 = m1.quantizer.state_dict()
    assert any(not torch.equal(b0[k], b1[k]) for k in b0 if b0[k].dtype.is_floating_point)


# ------------------------------------------------------------------ (7)
def test_plan_distillation_is_computed_on_caption_routed_rows_only():
    m1 = _student_model(0.5, gen_seed=7)
    out = _forward(m1, _inputs(), with_text=True)
    keep = ~out["student_routed_mask"]
    res = _crit("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "premask")(
        outputs=out, outputs_notext=None, epoch=0)
    t = out["routing_matrix_premask"].detach().float(); s = out["free_plan_premask"].float()
    tr, sr = t.sum(-1, keepdim=True), s.sum(-1, keepdim=True)
    valid = (tr.squeeze(-1) > 0) & keep.unsqueeze(-1)
    tn, sn = t / tr.clamp_min(1e-12), s / sr.clamp_min(1e-12)
    kl = (tn * (tn.clamp_min(1e-12).log() - sn.clamp_min(1e-12).log())).sum(-1)
    assert torch.allclose(res["loss_plan_distill"].float(), kl[valid].mean(), atol=1e-6)
    assert torch.allclose(res["free_plan_agree"].float(), out["free_plan_agree"][keep].float().mean(), atol=1e-6)


# ------------------------------------------------------------------ (8)
_ON = ("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--anchor_ss_source", "free_router", "--anchor_ss_p_end", "0.5")


def test_validator_accepts():
    _validate_anchor_source_args(_args())
    _validate_anchor_source_args(_args(*_ON))
    _validate_anchor_source_args(_args("--anchor_source", "memory", "--anchor_ss_p_end", "1.0", "--anchor_ss_horizon", "5"))


@pytest.mark.parametrize("argv,match", [
    (("--anchor_ss_source", "free_router"), "inert"),
    (("--anchor_ss_source", "free_router", "--anchor_ss_p_end", "0.5"), "requires --free_router anchors"),
    (_ON + ("--anchor_source", "memory"), "anchor_source codebook_mean"),
    (_ON + ("--disable_text_supervision",), "disable_text_supervision"),
    (_ON + ("--train_routing_mode", "codebook_mean"), "train_routing_mode text"),
    (("--anchor_ss_p_end", "0.5"), "memory\\|predictor|free_router"),
])
def test_validator_refuses(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_anchor_source_args(_args(*argv))


def test_log_columns_only_with_the_source_on():
    assert "student_routed_frac" not in _build_active_loss_types(_args())
    cols = _build_active_loss_types(_args(*_ON))
    assert "student_routed_frac" in cols and "anchor_ss_p" in cols
