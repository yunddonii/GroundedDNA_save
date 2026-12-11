"""(2026-11-17, stage V8 arm CWQ) --cibhash_visual_token_stage {prevq, quantized}: which slot tokens the per-slot visual-token
NT-Xent (cibhash) reads. prevq (default) = the pre-VQ tokens, unchanged; quantized = the STE-quantised slot tokens, whose forward value
is the codeword chosen for the slot and whose gradient goes to the pre-VQ token.

Drives the real parser, the real DNACodonHashLoss, the real model forward (synthetic CLIP) and the real startup validator.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_cibhash_path_args

from tests.test_train_routing_mode import _build, _model_args  # noqa: E402
from tests.test_cibhash_slot_negatives_centered_tau import BASE, _args, _crit, _outputs  # noqa: E402

Q = ("--cibhash_visual_token_stage", "quantized")


def _record(crit, store):
    orig = crit._loss_cibhash_visual_per_codebook

    def rec(sv1, sv2, **kw):
        store.append((sv1, sv2, kw)); return orig(sv1, sv2, **kw)
    crit._loss_cibhash_visual_per_codebook = rec


@pytest.fixture(scope="module")
def pair():
    model = _build(_model_args(adapter_dropout=0.0))
    out, out2 = _outputs(model)
    return model, out, out2


# ------------------------------------------------------------------ parser / constructor
def test_parser_default_and_choices():
    assert _args().cibhash_visual_token_stage == "prevq"
    assert _args(*Q).cibhash_visual_token_stage == "quantized"
    with pytest.raises(SystemExit):
        _args("--cibhash_visual_token_stage", "codeword")


def test_loss_constructor_default_and_bad_value():
    assert DNACodonHashLoss(SimpleNamespace()).cibhash_visual_token_stage == "prevq"
    with pytest.raises(ValueError, match="cibhash_visual_token_stage"):
        DNACodonHashLoss(SimpleNamespace(cibhash_visual_token_stage="codeword"))


# ------------------------------------------------------------------ what the model hands over
def test_model_quantized_tokens_are_the_chosen_codewords_with_a_straight_through_gradient(pair):
    model, out, _ = pair
    q, z, idx = out["quantized_tokens"], out["quantizer_input"], out["codebook_indices"]
    cb = model.quantizer.get_effective_codebooks()                         # [M, K, D]
    assert q.shape == z.shape == out["semantic_visual_tokens"].shape and q.requires_grad
    for m in range(q.shape[1]):
        assert torch.allclose(q[:, m], cb[m, idx[:, m]].to(q.dtype), atol=1e-5), m     # forward value = the codeword of the slot
    assert not torch.allclose(q, z, atol=1e-3)                             # and it is not the pre-VQ token
    g = torch.autograd.grad(q.sum(), z, retain_graph=True)[0]
    assert torch.allclose(g, torch.ones_like(g))                           # d q / d z = identity (straight-through)


# ------------------------------------------------------------------ which tensors the term reads
def test_default_reads_the_pre_vq_tokens_and_quantized_reads_the_codewords(pair):
    _, out, out2 = pair
    assert out.get("cibhash_visual_tokens") is None                       # no projection head in this build
    for flag, key in (((), "semantic_visual_tokens"), (("--cibhash_visual_token_stage", "prevq"), "semantic_visual_tokens"), (Q, "quantized_tokens")):
        store: list = []; crit = _crit(*flag); _record(crit, store)
        crit(outputs=out, outputs_view2=out2, epoch=0)
        assert len(store) == 1 and store[0][0] is out[key] and store[0][1] is out2[key], flag


def test_explicit_prevq_is_bit_identical_to_no_flag(pair):
    _, out, out2 = pair
    a = _crit()(outputs=out, outputs_view2=out2, epoch=0)
    b = _crit("--cibhash_visual_token_stage", "prevq")(outputs=out, outputs_view2=out2, epoch=0)
    n = 0
    for k in a:
        if torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k; n += 1
    assert n >= 10


def test_quantized_term_is_the_same_method_on_the_codewords_and_only_that_term_changes(pair):
    _, out, out2 = pair
    store: list = []; crit = _crit(*Q); _record(crit, store)
    b = crit(outputs=out, outputs_view2=out2, epoch=0)
    kw = store[0][2]
    direct, _ = _crit(*Q)._loss_cibhash_visual_per_codebook(out["quantized_tokens"], out2["quantized_tokens"], **kw)
    assert torch.allclose(b["loss_cibhash_ntxent"], direct, atol=1e-6)
    on_prevq, _ = _crit()._loss_cibhash_visual_per_codebook(out["semantic_visual_tokens"], out2["semantic_visual_tokens"], **kw)
    assert not torch.allclose(direct, on_prevq, atol=1e-4)
    a = _crit()(outputs=out, outputs_view2=out2, epoch=0)
    assert torch.allclose(a["loss_cibhash_ntxent"], on_prevq, atol=1e-6)
    for k in a:
        if k.startswith("loss_") and k not in ("loss", "loss_cibhash_ntxent") and torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k


def test_quantized_term_sends_gradient_to_the_pre_vq_tokens(pair):
    _, out, out2 = pair
    b = _crit(*Q)(outputs=out, outputs_view2=out2, epoch=0)
    g = torch.autograd.grad(b["loss_cibhash_ntxent"], out["quantizer_input"], retain_graph=True, allow_unused=True)[0]
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0


def test_rows_sharing_a_codeword_cannot_be_separated():
    """The known limit of a contrast on codewords: identical vectors for every row give the chance value log(2B - 1) per slot."""
    crit = _crit(*Q); B, M, D = 6, 5, 8
    same = torch.randn(1, M, D, generator=torch.Generator().manual_seed(0)).expand(B, M, D).clone()
    got, _ = crit._loss_cibhash_visual_per_codebook(same, same.clone(), temperature=0.3)
    assert torch.allclose(got, torch.tensor(math.log(2 * B - 1)), atol=1e-5)


def test_quantized_without_quantized_tokens_raises(pair):
    _, out, out2 = pair
    o = dict(out); o["quantized_tokens"] = None
    with pytest.raises(ValueError, match="quantized_tokens"):
        _crit(*Q)(outputs=o, outputs_view2=out2, epoch=0)
    o2 = dict(out2); o2.pop("quantized_tokens")
    with pytest.raises(ValueError, match="quantized_tokens"):
        _crit(*Q)(outputs=out, outputs_view2=o2, epoch=0)
    _crit()(outputs=o, outputs_view2=o2, epoch=0)                         # the default never needs them


# ------------------------------------------------------------------ startup validator
def test_validator_passes_defaults_and_the_arm():
    _validate_cibhash_path_args(_args())
    _validate_cibhash_path_args(_args(*BASE))
    _validate_cibhash_path_args(_args(*BASE, *Q))


@pytest.mark.parametrize("argv, needle", [
    (("--cibhash_ntxent_source", "visual_token", *Q), "lambda_cibhash_ntxent > 0"),
    (("--lambda_cibhash_ntxent", "1.0", *Q), "cibhash_ntxent_source visual_token"),
    ((*BASE, *Q, "--cibhash_visual_projection_head"), "cibhash_visual_projection_head"),
    ((*BASE, *Q, "--cibhash_local_queue", "64"), "cibhash_local_queue"),
    ((*BASE, *Q, "--vq_bypass_epochs", "2"), "vq_bypass_epochs"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_cibhash_path_args(_args(*argv))
