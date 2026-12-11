"""(2026-11-18, stage V8 arm CIR) caption relation on the clean forward's local CODON probabilities:
--caption_relation_stage codon reads continuous_codes_per_codebook[:, 1:] [B, 4, 3, 4] (softmax before argmax) and scores pairs
with s = -EH / (T / 2), EH_ij = (1/3) sum_l (1 - sum_b p_ilb p_jlb). Same masks, same SupCon reduction, same clean forward as RLA.
Checks (supervision checklist_ordered_execution_20261118 items 1-5): explicit branch (bridge does not catch codon), hand computation,
no normalisation / no detach, gradient reaches the codon heads and through the STE to the encoder side (quantizer input, visual
adapter) but not the EMA bank and not the global slot, unknown / self / uncovered rows, fixed four-slot mean, CURRENT unchanged
when off, parser / validator / constructor agree, a missing key fails. Real parser, real model forward (synthetic CLIP), real loss.
Run with GDNA_NUM_SEMANTIC_PARTS=5 (as the real runs)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_caption_relation import BASE, LB, T, _Stub, _args, _masks, _write_relation  # noqa: E402


def _eh_expected(p, masks, T):
    """Independent double-precision reference: explicit Hamming loops and the SupCon reduction written out per anchor."""
    B, M, L, _ = p.shape; per = []
    for m in range(1, M):
        pos, neg = masks[m - 1]; pm = p[:, m].double()
        s = torch.empty(B, B, dtype=torch.float64)
        for i in range(B):
            for j in range(B):
                eh = sum(1.0 - float((pm[i, l] * pm[j, l]).sum()) for l in range(L)) / L
                s[i, j] = -eh / (T / 2.0)
        li = []
        for i in range(B):
            P = [j for j in range(B) if pos[i, j]]; A = [j for j in range(B) if pos[i, j] or neg[i, j]]
            if not P:
                continue
            lse = torch.logsumexp(torch.stack([s[i, a] for a in A]), 0)
            li.append(-sum(s[i, q] - lse for q in P) / len(P))
        per.append(torch.stack(li).mean() if li else torch.zeros((), dtype=torch.float64))
    return torch.stack(per).sum() / (M - 1)


def _probs(B=5, M=5, seed=1):
    return torch.softmax(torch.randn(B, M, 3, 4, generator=torch.Generator().manual_seed(seed)) * 2.0, dim=-1)


def test_logits_are_expected_hamming_over_half_temperature():
    p = _probs()[:, 1]
    s = DNACodonHashLoss._codon_relation_logits(p, T)
    agree = torch.einsum("ilb,jlb->ij", p.double(), p.double()) / 3
    assert torch.allclose(s.double(), -(1 - agree) / (T / 2), atol=1e-6)
    oh = torch.nn.functional.one_hot(torch.tensor([[0, 1, 2], [0, 1, 3], [3, 2, 1]]), 4).float()
    eh = -DNACodonHashLoss._codon_relation_logits(oh, T) * (T / 2)
    assert torch.allclose(eh, torch.tensor([[0, 1 / 3, 1.], [1 / 3, 0, 1.], [1., 1., 0]]), atol=1e-6)   # one-hot: normalised Hamming
    u = torch.full((1, 3, 4), 0.25)
    assert float(-DNACodonHashLoss._codon_relation_logits(u, T)[0, 0] * (T / 2)) == pytest.approx(0.75)  # EH(p, p) > 0 unless one-hot


def test_term_matches_the_hand_computation_and_coverage():
    p = _probs(); masks = _masks(seed=2)
    got, cov = DNACodonHashLoss._loss_caption_relation(p, masks, T, similarity="eh")
    assert torch.allclose(got.double(), _eh_expected(p, masks, T), atol=1e-5)
    assert torch.allclose(cov, torch.stack([q.any(1).float().mean() for q, _ in masks]))


def test_unknown_rows_global_slot_empty_slots_and_fixed_mean():
    p = _probs(seed=3); masks = _masks(seed=4)
    for q, n in masks:                                   # row 4: unknown to everyone, no positive
        q[4, :] = q[:, 4] = False; n[4, :] = n[:, 4] = False
    a, _ = DNACodonHashLoss._loss_caption_relation(p, masks, T, similarity="eh")
    p2 = p.clone(); p2[4] = _probs(B=1, seed=9)[0]; p2[:, 0] = _probs(seed=10)[:, 0]
    b, _ = DNACodonHashLoss._loss_caption_relation(p2, masks, T, similarity="eh")
    assert torch.allclose(a, b)                          # unknown row and global slot do not enter
    none = [(torch.zeros(5, 5, dtype=torch.bool), n) for _, n in masks]
    z, cov = DNACodonHashLoss._loss_caption_relation(p, none, T, similarity="eh")
    assert float(z) == 0.0 and float(cov.sum()) == 0.0
    m5 = _masks(seed=5)                                  # slot-1 mask with 6 positive entries
    one = [m5[0]] + [(torch.zeros(5, 5, dtype=torch.bool), n) for _, n in m5[1:]]
    got, _ = DNACodonHashLoss._loss_caption_relation(p, one, T, similarity="eh")
    s1, _ = DNACodonHashLoss._loss_caption_relation(p[:, :2], [m5[0]], T, similarity="eh")
    assert float(s1) > 0 and torch.allclose(got, s1 / 4, atol=1e-6)   # empty slots count 0, denominator stays 4


def test_shape_checks_fail_clearly():
    with pytest.raises(ValueError, match=r"\[B, M, L, 4\]"):
        DNACodonHashLoss._loss_caption_relation(torch.randn(5, 5, 8), _masks(), T, similarity="eh")
    with pytest.raises(ValueError, match="tokens \\[B, M, D\\]"):
        DNACodonHashLoss._loss_caption_relation(_probs(), _masks(), T)
    with pytest.raises(ValueError, match="cos\\|eh"):
        DNACodonHashLoss._loss_caption_relation(_probs(), _masks(), T, similarity="js")


# ------------------------------------------------------------------ parser / validator / constructor
def test_parser_validator_constructor_agree(tmp_path):
    rel, *_ = _write_relation(tmp_path)
    a = _args(*BASE, "--lambda_caption_relation", "1.2", "--caption_relation_npz", str(rel), "--caption_relation_stage", "codon")
    assert a.caption_relation_stage == "codon"
    _validate_cibhash_path_args(a)
    c = DNACodonHashLoss(_args(*LB, "--caption_relation_stage", "codon"))
    assert c.caption_relation_stage == "codon"
    for extra, needle in ((("--vq_bypass_epochs", "2"), "vq_bypass_epochs"),
                          (("--codon_input_source", "routed"), "codon_input_source")):
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(_args(*a_argv(rel), *extra))
    with pytest.raises(ValueError, match="need --lambda_caption_relation > 0"):
        _validate_cibhash_path_args(_args("--caption_relation_stage", "codon"))


def a_argv(rel):
    return (*BASE, "--lambda_caption_relation", "1.2", "--caption_relation_npz", str(rel), "--caption_relation_stage", "codon")


# ------------------------------------------------------------------ wiring through the real model + loss
def _crit(stage, masks):
    c = DNACodonHashLoss(_args(*LB, "--caption_relation_stage", stage) if stage != "prevq" else _args(*LB))
    c.lambda_caption_relation = 1.2
    c._caption_relation = _Stub(masks)
    return c


@pytest.fixture(scope="module")
def outs():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    return m, (_forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, _inputs(99), with_text=True))


def test_codon_branch_reads_the_clean_codon_probabilities_not_bridge(outs):
    _, (_, _, oc) = outs
    c = _crit("codon", _masks(B=_B, seed=5))
    t = c._caption_relation_tokens(oc)
    assert t is oc["continuous_codes_per_codebook"] and t.dim() == 4 and t.shape[2:] == (3, 4)
    assert t.shape[1] == 5                                # global + 4 local; the term reads 1..4 only
    with pytest.raises(ValueError, match="did not provide"):
        c._caption_relation_tokens({k: v for k, v in oc.items() if k != "continuous_codes_per_codebook"})


def test_on_adds_exactly_lambda_times_the_codon_term_and_off_is_current(outs):
    _, (o1, o2, oc) = outs; rows = torch.arange(_B); mk = _masks(B=_B, seed=5)
    off = DNACodonHashLoss(_args(*LB))(outputs=o1, outputs_view2=o2, epoch=0)
    c = _crit("codon", mk); on = c(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    for k in off:
        if torch.is_tensor(off[k]) and k != "loss":
            assert torch.equal(off[k], on[k]), k          # every CURRENT component unchanged
    ref = _eh_expected(oc["continuous_codes_per_codebook"].detach(), mk, c.cibhash_temperature)
    assert float(on["loss_caption_relation"]) > 0.0
    assert torch.allclose(on["loss_caption_relation"].double(), ref, atol=1e-5)
    assert torch.allclose(on["loss"], off["loss"] + 1.2 * on["loss_caption_relation"], atol=1e-6)
    rla = _crit("prevq", mk)(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    assert not torch.allclose(rla["loss_caption_relation"], on["loss_caption_relation"])   # control: a different term


def test_gradient_reaches_heads_and_encoder_side_not_bank_not_global():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"), seed=3)
    oc = _forward(m, _inputs(77), with_text=True)
    c = _crit("codon", _masks(B=_B, seed=5))
    p = c._caption_relation_tokens(oc)
    loss, _ = c._loss_caption_relation(p, c._caption_relation._m, T, similarity="eh")
    assert loss.requires_grad and float(loss) > 0
    heads = [q for q in m.codon_heads.parameters() if q.requires_grad]
    va = [q for q in m.visual_adapter.parameters() if q.requires_grad]
    z = oc["quantizer_input"]
    g = torch.autograd.grad(loss, [p, z] + heads + va, allow_unused=True, retain_graph=True)
    gp, gz, gh, gva = g[0], g[1], g[2:2 + len(heads)], g[2 + len(heads):]
    assert float(gp[:, 1:].abs().sum()) > 0 and float(gp[:, 0].abs().sum()) == 0.0     # local slots only
    assert gz is not None and float(gz[:, 1:].abs().sum()) > 0                          # STE -> pre-VQ tokens
    assert sum(float(x.abs().sum()) for x in gh if x is not None) > 0                    # codon heads
    assert sum(float(x.abs().sum()) for x in gva if x is not None) > 0                   # encoder side (visual adapter)
    assert not m.quantizer.codebooks.requires_grad                                       # EMA bank: buffer, no gradient
    assert all(x is None or float(x.abs().sum()) == 0.0 for x in gh[:len(list(m.codon_heads[0].parameters()))])  # global head none


def test_no_normalisation_and_both_sides_carry_gradient():
    p = _probs(B=4).requires_grad_(True)
    pos = torch.zeros(4, 4, dtype=torch.bool); pos[0, 1] = pos[1, 0] = True
    neg = torch.zeros(4, 4, dtype=torch.bool); neg[0, 2] = neg[2, 0] = neg[1, 3] = neg[3, 1] = True
    loss, _ = DNACodonHashLoss._loss_caption_relation(p, [(pos, neg)] * 4, T, similarity="eh")
    g = torch.autograd.grad(loss, p)[0]
    for r in range(4):
        assert float(g[r, 1:].abs().sum()) > 0           # anchor and partner rows both move (nothing detached)
    q = p.detach() * 3.0                                 # scaling the inputs changes the score (no cosine normalisation)
    l2, _ = DNACodonHashLoss._loss_caption_relation(q, [(pos, neg)] * 4, T, similarity="eh")
    assert not torch.allclose(loss.detach(), l2)
