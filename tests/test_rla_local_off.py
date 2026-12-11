"""(2026-11-18, stage V8 arm RLO) RLA minus the local-slot instance NT-Xent: --cibhash_local_target none
--cibhash_ntxent_slot_norm all on top of the caption-relation term. No source change; this checks the existing flags as
combined for the arm, on one shared initial state before any optimizer step:
  - model: identical common outputs and identical buffers (EMA codebooks) after the same forwards; the only allowed extra output
    is the cached-text key that --cibhash_local_target != instance switches on;
  - loss: the relation term and every other component equal; loss_cibhash_ntxent = global slot term / 5 (RLA: mean of 5 slot
    terms); the total differs by exactly lambda_cibhash_ntxent x (sum of the four local slot terms) / 5.
Real parser, real model forward (synthetic CLIP), real DNACodonHashLoss; the relation table is a stub of the bound class."""
from __future__ import annotations

import pytest
import torch

from loss_siglip2 import DNACodonHashLoss

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_caption_relation import LB, _Stub, _args, _masks  # noqa: E402

OFF = ("--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all")
ALLOWED_EXTRA = {"text_part_raw_cached"}


def _three(local_target):
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema", cibhash_local_target=local_target))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    outs = (_forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, _inputs(99), with_text=True))
    return m, outs


def _same(a, b, path=""):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict), path
        for k in a:
            if k in b:
                _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float, str, bool)) or a is None:
        assert a == b, path


@pytest.fixture(scope="module")
def pair():
    return _three("instance"), _three("none")


def _crit(masks, *extra):
    a = _args(*LB, *extra); a.lambda_caption_relation = 1.2; a.caption_relation_npz = "unused"
    import dna_utils.caption_relation as cr
    orig = cr.CaptionRelation
    cr.CaptionRelation = lambda path: _Stub(masks)
    try:
        return DNACodonHashLoss(a)
    finally:
        cr.CaptionRelation = orig


def test_model_outputs_and_buffers_match_and_only_the_cached_text_key_is_added(pair):
    (ma, oa), (mb, ob) = pair
    for a, b in zip(oa, ob):
        extra_b, extra_a = set(b) - set(a), set(a) - set(b)
        assert extra_a == set() and extra_b <= ALLOWED_EXTRA, (extra_a, extra_b)
        _same(a, b)
    sa, sb = ma.state_dict(), mb.state_dict()
    assert set(sa) == set(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k                    # EMA codebooks / usage counters progress identically


def test_loss_differs_only_by_the_four_local_instance_terms(pair):
    (_, oa), (_, ob) = pair
    rows = torch.arange(_B); mk = _masks(B=_B, seed=5)
    ca, cb = _crit(mk), _crit(mk, *OFF)
    assert cb.cibhash_local_target == "none" and cb.cibhash_ntxent_slot_norm == "all" and cb.caption_relation_exclude == "none"
    la = ca(outputs=oa[0], outputs_view2=oa[1], epoch=0, outputs_clean=oa[2], rows=rows)
    lb = cb(outputs=ob[0], outputs_view2=ob[1], epoch=0, outputs_clean=ob[2], rows=rows)
    assert float(la["loss_caption_relation"]) > 0.0
    assert torch.equal(la["loss_caption_relation"], lb["loss_caption_relation"])
    for k in la:
        if k not in ("loss", "loss_cibhash_ntxent") and torch.is_tensor(la[k]):
            assert k in lb and torch.equal(la[k], lb[k]), k
    sv1, sv2 = oa[0]["semantic_visual_tokens"], oa[1]["semantic_visual_tokens"]
    M = sv1.shape[1]; T = ca.cibhash_temperature
    term = [ca._loss_cibhash_visual_per_codebook(sv1[:, m:m + 1], sv2[:, m:m + 1], temperature=T)[0] for m in range(M)]
    assert torch.allclose(la["loss_cibhash_ntxent"], torch.stack(term).mean())
    assert torch.allclose(lb["loss_cibhash_ntxent"], term[0] / M)                          # the global term keeps its 1/M share
    local = torch.stack(term[1:]).sum() / M
    assert float(local) > 0.0
    assert torch.allclose(la["loss"] - lb["loss"], ca.lambda_cibhash_ntxent * local, atol=1e-5)


def test_computed_norm_would_raise_the_global_term_five_fold(pair):
    (_, oa), _ = pair
    c = _crit(_masks(B=_B, seed=5), "--cibhash_local_target", "none")
    sv1, sv2 = oa[0]["semantic_visual_tokens"], oa[1]["semantic_visual_tokens"]
    g = c._loss_cibhash_visual_per_codebook(sv1[:, :1], sv2[:, :1], temperature=c.cibhash_temperature)[0]
    got = c._loss_cibhash_visual_per_codebook(sv1, sv2, temperature=c.cibhash_temperature, local_target="none")[0]
    assert torch.allclose(got, g)                                                          # weight 1, not 1/5: the arm must use "all"
