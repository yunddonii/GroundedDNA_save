"""(2026-11-18, stage V8 round 3, arm RLX) --caption_relation_exclude {none, positive}: in the per-slot instance NT-Xent of the two
augmented views, local slot m drops from its denominator the image pairs that the caption-relation table marks positive on axis m (the
pairs the caption-relation term pulls), in both views; the augmentation partner and the global slot are unchanged; training batches only.

Drives the real parser, the real startup validator, the real NT-Xent method, the real DNACodonHashLoss forward and the real model
forward (synthetic CLIP), with the relation table stubbed as in tests/test_caption_relation.py.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_caption_relation import BASE, LB, _Stub, _args, _masks, _write_relation  # noqa: E402

X = ("--caption_relation_exclude", "positive")


def _hand(v1, v2, T, excl):
    """Instance NT-Xent per slot with static T; local slot m drops excl[m - 1].repeat(2, 2) from the denominator."""
    B, M, _ = v1.shape; per = []
    for m in range(M):
        v = F.normalize(torch.cat([v1[:, m], v2[:, m]]).double(), dim=-1); s = (v @ v.T) / T
        drop = torch.eye(2 * B, dtype=torch.bool)
        if m > 0 and excl is not None:
            drop = drop | excl[m - 1].repeat(2, 2)
        li = []
        for i in range(2 * B):
            p = (i + B) % (2 * B)
            keep = [j for j in range(2 * B) if not drop[i, j]]
            li.append(-(s[i, p] - torch.logsumexp(s[i, keep], 0)))
        per.append(torch.stack(li).mean())
    return torch.stack(per).mean()


def _toks(B=5, M=5, D=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    v1 = torch.randn(B, M, D, generator=g); return v1, v1 + 0.3 * torch.randn(B, M, D, generator=g)


# ------------------------------------------------------------------ the NT-Xent method
def test_method_without_mask_is_bit_identical_and_with_mask_matches_the_hand_computation():
    v1, v2 = _toks(); c = DNACodonHashLoss(_args(*LB)); ex = [p for p, _ in _masks(B=5, seed=3)]
    a = c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3)[0]
    b = c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, exclude_pos=None)[0]
    assert torch.equal(a, b) and torch.allclose(a.double(), _hand(v1, v2, 0.3, None), atol=1e-6)
    e = c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, exclude_pos=ex)[0]
    assert torch.allclose(e.double(), _hand(v1, v2, 0.3, ex), atol=1e-6) and not torch.allclose(e, a)
    z = c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, exclude_pos=[torch.zeros(5, 5, dtype=torch.bool)] * 4)[0]
    assert torch.equal(z, a)                                                # an empty mask changes nothing


def test_an_excluded_pair_sends_no_gradient_through_the_anchor_row_and_the_global_slot_is_untouched():
    v1, v2 = _toks(); c = DNACodonHashLoss(_args(*LB))
    ex = [torch.zeros(5, 5, dtype=torch.bool) for _ in range(4)]; ex[0][0, 1] = ex[0][1, 0] = True      # slot 1: images 0 and 1
    t1 = v1.clone().requires_grad_(True)
    base = c._loss_cibhash_visual_per_codebook(t1, v2, temperature=0.3)[0]
    g0 = torch.autograd.grad(base, t1)[0]
    t1b = v1.clone().requires_grad_(True)
    exl = c._loss_cibhash_visual_per_codebook(t1b, v2, temperature=0.3, exclude_pos=ex)[0]
    g1 = torch.autograd.grad(exl, t1b)[0]
    assert torch.equal(g0[:, 0], g1[:, 0]) and torch.equal(g0[:, 2:], g1[:, 2:])          # global slot and slots 2-4 unchanged
    assert not torch.allclose(g0[:, 1], g1[:, 1])                                          # slot 1 changed
    assert torch.allclose(exl.double(), _hand(v1, v2, 0.3, ex), atol=1e-6)


def test_every_negative_removed_gives_zero_loss_for_that_slot_and_a_true_diagonal_is_refused():
    v1, v2 = _toks(B=3); c = DNACodonHashLoss(_args(*LB))
    full = torch.ones(3, 3, dtype=torch.bool); full.fill_diagonal_(False)
    l = c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, exclude_pos=[full] * 4)[0]
    assert torch.allclose(l.double(), _hand(v1, v2, 0.3, [full] * 4), atol=1e-6)
    assert torch.allclose(l.double(), _hand(v1[:, :1], v2[:, :1], 0.3, None) / 5, atol=1e-6)   # local slots give 0; slot 0 keeps its 1/5 share
    bad = torch.eye(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="False diagonal"):
        c._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, exclude_pos=[bad] * 4)


# ------------------------------------------------------------------ parser / constructor / validator / log keys
def test_parser_default_choices_and_constructor():
    assert _args().caption_relation_exclude == "none" and _args(*X).caption_relation_exclude == "positive"
    with pytest.raises(SystemExit):
        _args("--caption_relation_exclude", "unknown")
    with pytest.raises(ValueError, match="needs --lambda_caption_relation > 0"):
        DNACodonHashLoss(_args(*LB, *X))


def test_validator(tmp_path):
    p, *_ = _write_relation(tmp_path)
    rel = (*BASE, "--lambda_caption_relation", "1.2", "--caption_relation_npz", str(p))
    vt = ("--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token")
    _validate_cibhash_path_args(_args(*rel, *vt, *X))
    for argv, needle in (((*BASE, *vt, *X), "lambda_caption_relation > 0"), ((*rel, "--cibhash_ntxent_source", "visual_token", *X), "lambda_cibhash_ntxent > 0"),
                         ((*rel, "--lambda_cibhash_ntxent", "1.5", *X), "cibhash_ntxent_source visual_token")):
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(_args(*argv))
    for attr, val, needle in (("cibhash_local_target", "axis_soft", "local_target instance"), ("cibhash_slot_negatives", "local", "slot_negatives"),
                              ("cibhash_local_queue", 8, "local_queue")):
        a = _args(*rel, *vt, *X); setattr(a, attr, val)
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(a)


def test_log_key_only_when_on(tmp_path):
    p, *_ = _write_relation(tmp_path)
    rel = (*BASE, "--lambda_caption_relation", "1.2", "--caption_relation_npz", str(p), "--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token")
    off, on = _build_active_loss_types(_args(*rel)), _build_active_loss_types(_args(*rel, *X))
    assert "caption_relation_excluded" not in off and [k for k in on if k != "caption_relation_excluded"] == off and "caption_relation_excluded" in on


# ------------------------------------------------------------------ wiring through the loss forward
@pytest.fixture(scope="module")
def outs():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    return _forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, _inputs(99), with_text=True)


def _crit(masks, *extra):
    a = _args(*LB, *extra); a.lambda_caption_relation = 1.2; a.caption_relation_npz = "unused"
    import dna_utils.caption_relation as cr
    orig = cr.CaptionRelation
    cr.CaptionRelation = lambda path: _Stub(masks)
    try:
        c = DNACodonHashLoss(a)
    finally:
        cr.CaptionRelation = orig
    return c


def test_forward_on_masks_exactly_the_relation_positives_and_reports_their_share(outs):
    o1, o2, oc = outs; rows = torch.arange(_B); mk = _masks(B=_B, seed=5)
    off = _crit(mk)(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    c = _crit(mk, *X); on = c(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    ex = [p for p, _ in mk]
    sv1, sv2 = o1["semantic_visual_tokens"], o2["semantic_visual_tokens"]
    want_off = DNACodonHashLoss(_args(*LB))._loss_cibhash_visual_per_codebook(sv1, sv2, temperature=c.cibhash_temperature, text_part_raw=o1.get("text_global_feat"),
                                                                              dynamic_tau_alpha=0.0)[0]
    assert torch.allclose(off["loss_cibhash_ntxent"], want_off)
    want_on = c._loss_cibhash_visual_per_codebook(sv1, sv2, temperature=c.cibhash_temperature, exclude_pos=ex)[0]
    assert torch.allclose(on["loss_cibhash_ntxent"], want_on) and not torch.allclose(on["loss_cibhash_ntxent"], off["loss_cibhash_ntxent"])
    assert torch.allclose(on["loss_caption_relation"], off["loss_caption_relation"])           # the attraction term is unchanged
    share = sum(float(p.sum()) for p in ex) / (4 * _B * (_B - 1))
    assert float(on["caption_relation_excluded"]) == pytest.approx(share) and "caption_relation_excluded" not in off
    for k in off:
        if k not in ("loss", "loss_cibhash_ntxent") and torch.is_tensor(off[k]):
            assert torch.equal(off[k], on[k]), k


def test_forward_without_rows_validation_is_unchanged(outs):
    o1, o2, _ = outs; mk = _masks(B=_B, seed=5)
    off = _crit(mk)(outputs=o1, outputs_view2=o2, epoch=0); on = _crit(mk, *X)(outputs=o1, outputs_view2=o2, epoch=0)
    assert torch.equal(off["loss_cibhash_ntxent"], on["loss_cibhash_ntxent"]) and float(on["caption_relation_excluded"]) == 0.0
