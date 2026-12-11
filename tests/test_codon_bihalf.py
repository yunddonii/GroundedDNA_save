"""(2026-11-18, stage V8 round 3, arm BHC) --codon_bihalf {off, codeword}: Bi-half balanced base assignment at the codeword level.
off (default) = unchanged. codeword = on training forwards, per slot and codon position, the batch's codewords (mass = images using them)
are transported to the four bases with equal column mass (exact EMD, cost 1 - p); each codeword takes the base with the largest share of
its row; this one-hot replaces the argmax one-hot as the straight-through code and as the lambda_quant commitment target.

Drives the pure assignment function, the real parser, the real startup validator, the real model forward (synthetic CLIP) and the real
DNACodonHashLoss.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from loss_siglip2 import DNACodonHashLoss
from model_siglip2 import bihalf_codeword_assign
from train_siglip2 import _build_active_loss_types, _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_cibhash_slot_negatives_centered_tau import BASE, _args  # noqa: E402

ON = ("--codon_bihalf", "codeword")
OK = ("--no_gumbel_softmax", "--disable_global_gate", "--lambda_quant", "0.05")


def _probs(Bn, M, L, groups, seed=0, noise=0.0):
    """[Bn, M, L, 4] probabilities that depend only on the group (codeword) of each row, plus optional tiny noise."""
    g = torch.Generator().manual_seed(seed)
    base = torch.softmax(torch.randn(int(groups.max()) + 1, M, L, 4, generator=g) * 2, -1)
    p = base[groups]
    if noise:
        p = p + noise * torch.rand(p.shape, generator=g); p = p / p.sum(-1, keepdim=True)
    return p


# ------------------------------------------------------------------ the assignment itself
def test_one_hot_shape_and_same_codeword_same_base_even_with_rounding_noise():
    Bn, M, L = 16, 5, 3
    idx = torch.randint(0, 6, (Bn, M), generator=torch.Generator().manual_seed(1))
    p = _probs(Bn, M, L, idx[:, 0], seed=2, noise=1e-7)           # slot-0 grouping drives the scores; other slots reuse it
    oh, base, st = bihalf_codeword_assign(p, idx)
    assert oh.shape == p.shape and oh.dtype == p.dtype and torch.all(oh.sum(-1) == 1)
    assert torch.equal(oh.argmax(-1), base)
    for m in range(M):
        for k in idx[:, m].unique():
            rows = (idx[:, m] == k)
            assert (base[rows, m] == base[rows, m][0]).all(), (m, int(k))
    assert set(st) == {"bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows"}


def test_distinct_codewords_all_preferring_one_base_are_split_into_exact_quarters():
    Bn = 16
    p = torch.full((Bn, 1, 1, 4), 0.1); p[:, 0, 0, 0] = 0.7                  # every row prefers base 0
    p[:, 0, 0, 0] += torch.linspace(0, 0.05, Bn); p = p / p.sum(-1, keepdim=True)
    idx = torch.arange(Bn).view(Bn, 1)
    oh, base, st = bihalf_codeword_assign(p, idx)
    counts = torch.bincount(base.view(-1), minlength=4)
    assert counts.tolist() == [4, 4, 4, 4]
    assert float(st["bihalf_maxshare"]) == pytest.approx(0.25) and float(st["bihalf_maxshare_argmax"]) == pytest.approx(1.0)
    assert float(st["bihalf_changed"]) == pytest.approx(0.75)


def test_assignment_is_the_exact_optimum_for_unit_rows_brute_force():
    rng = np.random.default_rng(0)
    for trial in range(6):
        Bn = 8
        p = torch.tensor(rng.dirichlet(np.ones(4), size=Bn)).view(Bn, 1, 1, 4)
        idx = torch.arange(Bn).view(Bn, 1)
        _, base, _ = bihalf_codeword_assign(p, idx)
        got = float(sum(1 - p[i, 0, 0, base[i, 0, 0]] for i in range(Bn)))
        assert torch.bincount(base.view(-1), minlength=4).tolist() == [2, 2, 2, 2]
        best = min(sum(1 - float(p[i, 0, 0, a[i]]) for i in range(Bn))
                   for a in set(itertools.permutations([0, 0, 1, 1, 2, 2, 3, 3])))
        assert got == pytest.approx(best, abs=1e-12), trial


def test_balanced_argmax_is_left_unchanged():
    Bn = 16
    groups = torch.arange(Bn) // 4                                          # 4 codewords x 4 images
    p = torch.full((4, 1, 1, 4), 0.1)
    for k in range(4):
        p[k, 0, 0, k] = 0.7
    p = p[groups]
    oh, base, st = bihalf_codeword_assign(p, groups.view(Bn, 1))
    assert torch.equal(base[:, 0, 0], groups) and float(st["bihalf_changed"]) == 0.0


def test_a_codeword_heavier_than_a_quarter_keeps_one_base_and_is_reported_as_split():
    Bn = 8
    groups = torch.tensor([0, 0, 0, 0, 1, 2, 3, 4])                         # codeword 0 carries half of the batch
    p = torch.full((5, 1, 1, 4), 0.1); p[:, 0, 0, 1] = 0.7                  # all prefer base 1
    p = p[groups]
    _, base, st = bihalf_codeword_assign(p, groups.view(Bn, 1))
    assert len(set(base[:4, 0, 0].tolist())) == 1                           # one base for the heavy codeword
    assert float(st["bihalf_split_rows"]) >= 1.0


def test_deterministic_and_consumes_no_random_state():
    Bn, M, L = 12, 5, 3
    idx = torch.randint(0, 5, (Bn, M), generator=torch.Generator().manual_seed(3))
    p = _probs(Bn, M, L, idx[:, 1], seed=4)
    t0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
    a = bihalf_codeword_assign(p, idx)[1]; b = bihalf_codeword_assign(p, idx)[1]
    assert torch.equal(a, b) and torch.equal(torch.get_rng_state(), t0) and np.array_equal(np.random.get_state()[1], n0)


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError, match="bihalf"):
        bihalf_codeword_assign(torch.rand(4, 5, 3, 3), torch.zeros(4, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="bihalf"):
        bihalf_codeword_assign(torch.rand(4, 5, 3, 4), torch.zeros(4, 4, dtype=torch.long))


# ------------------------------------------------------------------ parser / validator / log keys
def test_parser_default_and_choices():
    assert _args().codon_bihalf == "off"
    assert _args(*ON).codon_bihalf == "codeword"
    with pytest.raises(SystemExit):
        _args("--codon_bihalf", "image")


def test_validator_accepts_the_current_codon_path_and_refuses_each_violation():
    _validate_cibhash_path_args(_args(*BASE, *OK, *ON))
    _validate_cibhash_path_args(_args(*BASE, *OK))                           # off: nothing new is checked
    for extra, needle in ((("--lambda_quant", "0.0"), "lambda_quant"), ((), "Gumbel")):
        argv = [a for a in OK if a != "--no_gumbel_softmax"] if needle == "Gumbel" else list(OK)
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(_args(*BASE, *argv, *ON, *extra))
    with pytest.raises(ValueError, match="disable_global_gate"):
        _validate_cibhash_path_args(_args(*BASE, "--no_gumbel_softmax", "--lambda_quant", "0.05", *ON))
    for setattr_kv, needle in ((("codon_residual_gamma", 0.5), "codon_residual_gamma"), (("codon_input_source", "routed"), "codon_input_source"),
                               (("codon_text_anchor", True), "codon_text_anchor"), (("concept_codebook_npz", "/x.npz"), "concept_codebook_npz")):
        a = _args(*BASE, *OK, *ON); setattr(a, *setattr_kv)
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(a)


def test_log_keys_only_when_on():
    keys_off = _build_active_loss_types(_args(*BASE, *OK)); keys_on = _build_active_loss_types(_args(*BASE, *OK, *ON))
    new = ["bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows"]
    assert not set(new) & set(keys_off) and [k for k in keys_on if k not in new] == keys_off and all(k in keys_on for k in new)


# ------------------------------------------------------------------ model forward
def _pair(**kw):
    a = _model_args(adapter_dropout=0.0, disable_global_gate=True, **kw)
    return _build(a)


def test_model_default_and_explicit_off_are_bit_identical_and_emit_no_balanced_code():
    m0 = _pair(); m1 = _pair(codon_bihalf="off")
    o0 = _forward(m0, _inputs(), with_text=True); o1 = _forward(m1, _inputs(), with_text=True)
    assert "dna_hash_code_balanced" not in o0 and "dna_hash_code_balanced" not in o1 and "bihalf_changed" not in o1
    for k in ("continuous_code", "dna_hash_code_st", "dna_hash_code", "dna_hash_code_hard"):
        assert torch.equal(o0[k], o1[k]), k
    assert torch.equal(o0["dna_hash_code_st"], o0["dna_hash_code_hard"])      # forward value of the ST code = argmax one-hot


def test_model_on_training_forward_uses_the_balanced_code_with_a_straight_through_gradient():
    m = _pair(codon_bihalf="codeword")
    o = _forward(m, _inputs(), with_text=True)
    bal, st, u, idx = o["dna_hash_code_balanced"], o["dna_hash_code_st"], o["continuous_code"], o["codebook_indices"]
    assert bal.shape == u.shape and torch.all(bal.sum(-1) == 1) and not bal.requires_grad
    assert torch.allclose(st, bal) and torch.equal(o["dna_hash_code"], st) and st.requires_grad
    cc = o["continuous_codes_per_codebook"]                                  # st is built from the per-codebook probabilities
    g = torch.autograd.grad((st * torch.arange(4.0)).sum(), cc, retain_graph=True)[0]
    assert torch.allclose(g, torch.arange(4.0).expand_as(g))                 # d st / d p = identity (straight-through)
    M = idx.shape[1]; base = bal.view(_B, M, 3, 4).argmax(-1)
    for m in range(M):
        for k in idx[:, m].unique():
            r = idx[:, m] == k
            assert (base[r, m] == base[r, m][0]).all()                       # same codeword -> same base inside the batch
    ref = bihalf_codeword_assign(o["continuous_codes_per_codebook"], idx)[0]
    assert torch.equal(ref.reshape(_B, -1, 4), bal)
    for k in ("bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows"):
        assert o[k].dim() == 0 and not o[k].requires_grad


def test_model_on_eval_forward_keeps_the_argmax():
    m = _pair(codon_bihalf="codeword").eval()
    with torch.no_grad():
        o = _forward(m, _inputs(), with_text=False)
    assert "dna_hash_code_balanced" not in o and torch.equal(o["dna_hash_code_st"], o["dna_hash_code_hard"])


def test_model_refuses_an_unknown_value():
    with pytest.raises(ValueError, match="codon_bihalf"):
        _pair(codon_bihalf="image")


# ------------------------------------------------------------------ loss
def _crit(*argv):
    return DNACodonHashLoss(_args(*BASE, *OK, *argv))


def _quant(crit, out):
    return crit(outputs=out, epoch=0)["loss_quant"]


def test_loss_target_is_the_balanced_code_when_on_and_present():
    m = _pair(codon_bihalf="codeword")
    o = _forward(m, _inputs(), with_text=True)
    u, bal, hard = o["continuous_code"], o["dna_hash_code_balanced"], o["dna_hash_code_hard"]
    on = _quant(_crit(*ON), o); off = _quant(_crit(), o)
    assert torch.allclose(on, F.mse_loss(u, bal)) and torch.allclose(off, F.mse_loss(u, hard))
    g = torch.autograd.grad(on, u, retain_graph=True)[0]
    assert torch.allclose(g, 2 * (u - bal) / u.numel(), atol=1e-7)
    r = _crit(*ON)(outputs=o, epoch=0)
    assert all(torch.equal(r[k], o[k]) for k in ("bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows"))


def test_loss_uses_the_argmax_when_the_balanced_code_is_absent_and_ignores_it_when_off():
    m = _pair(codon_bihalf="codeword")
    o = _forward(m, _inputs(), with_text=True)
    o_noeval = {k: v for k, v in o.items() if k not in ("dna_hash_code_balanced", "bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows")}
    r = _crit(*ON)(outputs=o_noeval, epoch=0)
    assert torch.allclose(r["loss_quant"], F.mse_loss(o["continuous_code"], o["dna_hash_code_hard"]))
    assert all(float(r[k]) == 0.0 for k in ("bihalf_changed", "bihalf_maxshare", "bihalf_maxshare_argmax", "bihalf_split_rows"))
    r_off = _crit()(outputs=o, epoch=0)                                      # off: a balanced code in the outputs is not read
    assert torch.allclose(r_off["loss_quant"], F.mse_loss(o["continuous_code"], o["dna_hash_code_hard"])) and "bihalf_changed" not in r_off


def test_loss_constructor_refuses_an_unknown_value():
    assert DNACodonHashLoss(SimpleNamespace()).codon_bihalf == "off"
    with pytest.raises(ValueError, match="codon_bihalf"):
        DNACodonHashLoss(SimpleNamespace(codon_bihalf="image"))


def test_a_tied_split_row_takes_the_head_argmax_not_the_lowest_base():
    groups = torch.tensor([0, 0, 1, 2])                                     # codeword 0 carries two images; columns hold one each
    p = torch.tensor([[0.30, 0.40, 0.15, 0.15], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]).view(3, 1, 1, 4)[groups]
    _, base, st = bihalf_codeword_assign(p, groups.view(4, 1))
    assert base[0, 0, 0] == base[1, 0, 0] == 1 and base[2, 0, 0] == 2 and base[3, 0, 0] == 3   # row [1, 1, 0, 0] tied -> head argmax 1
    assert float(st["bihalf_split_rows"]) == 1.0
