"""(2026-10-15, Stage PD addendum K) --codon_head_structure {shared, per_position, tree}.

CPU only. Real parser, real model (fake CLIP shell, cached path), real DNACodonHashLoss.

Pinned:
  (1) parser default and closed choices;
  (2) default model: no structured parameters, codon_joint_probs None;
  (3) building per_position / tree consumes no global RNG; every shared parameter is identical; the only new keys are
      codon_heads.*.pos{1,2}_{w,b};
  (4) at step 0 both structures compute the legacy head (logits, codes) in training and in eval, for the full model forward;
  (5) tree: position 1 uses the classifier selected by base 0, position 2 the one selected by (base 0, base 1), train and eval;
  (6) tree: exact joint = p0(a) p1(k|a) p2(m|a,k) in the order a*16 + k*4 + m, sums to 1;
  (7) tree gradients: only the selected prefix classifiers receive gradient; the earlier position's classifier receives
      gradient through the straight-through term in training; no straight-through term in eval;
  (8) decode_codeword equals the eval forward on codeword inputs (greedy prefix);
  (9) codon_joint uses the exact joint when the model provides it (hand computation) and is unchanged otherwise;
  (10) refusals: incompatible head options, the fixed concept layout, codeword-level codon losses;
  (11) checkpoint round trip; (12) extraction encodes with the tree head and matches the deployment forward.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import model_siglip2 as MS
from config import Config
from loss_siglip2 import DNACodonHashLoss

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402

_STRUCT = ("per_position", "tree")


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _m(**kw):
    base = dict(axis_center="anchors", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                lambda_codon_joint=0.03)
    base.update(kw)
    return _model_args(**base)


def _head(structure="tree", chunk=5, seed=0):
    torch.manual_seed(seed)
    return MS.CodonHead(3 * chunk, use_gumbel_softmax=False, structure=structure)


def _randomise(head, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in head.parameters():
            p.copy_(torch.randn(p.shape, generator=g))


# ------------------------------------------------------------------ (1)
def test_parser_default_and_choices():
    assert _args().codon_head_structure == "shared"
    assert _args("--codon_head_structure", "tree").codon_head_structure == "tree"
    with pytest.raises(SystemExit):
        _args("--codon_head_structure", "rnn")


# ------------------------------------------------------------------ (2)
def test_default_model_has_no_structured_parameters_and_no_joint():
    m0 = _build(_m(), seed=0)
    assert not any(".pos1_" in k or ".pos2_" in k for k in m0.state_dict())
    out = _forward(m0, _inputs(), with_text=True)
    assert out["codon_joint_probs"] is None


# ------------------------------------------------------------------ (3)
@pytest.mark.parametrize("structure", _STRUCT)
def test_structure_consumes_no_global_rng_and_shared_parameters_are_identical(structure):
    m0 = _build(_m(), seed=0); r0 = torch.rand(5)
    m1 = _build(_m(codon_head_structure=structure), seed=0); r1 = torch.rand(5)
    assert torch.equal(r0, r1)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    extra = set(sd1) - set(sd0)
    assert set(sd0) <= set(sd1) and extra
    assert all(k.startswith("codon_heads.") and (".pos1_" in k or ".pos2_" in k) for k in extra), sorted(extra)[:4]
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), k
    n1, n2 = (1, 1) if structure == "per_position" else (4, 16)
    assert tuple(sd1["codon_heads.1.pos1_w"].shape)[0] == n1 and tuple(sd1["codon_heads.1.pos2_w"].shape)[0] == n2


# ------------------------------------------------------------------ (4)
@pytest.mark.parametrize("structure", _STRUCT)
@pytest.mark.parametrize("train", [True, False])
def test_step0_equals_the_legacy_head_in_the_full_forward(structure, train):
    m0 = _build(_m(), seed=0); m1 = _build(_m(codon_head_structure=structure), seed=0)
    if not train:
        m0.eval(); m1.eval()
    o0, o1 = _forward(m0, _inputs(), with_text=True), _forward(m1, _inputs(), with_text=True)
    assert torch.equal(o0["base_indices"], o1["base_indices"])
    assert torch.allclose(o0["continuous_code"], o1["continuous_code"], atol=1e-6)
    if structure == "tree":
        assert tuple(o1["codon_joint_probs"].shape) == (_B, m1.num_codebooks, 64)
    else:
        assert o1["codon_joint_probs"] is None


# ------------------------------------------------------------------ (5)
@pytest.mark.parametrize("train", [True, False])
def test_tree_selects_the_prefix_classifiers(train):
    h = _head(); _randomise(h); h.train(train)
    x = torch.randn(7, 15, generator=torch.Generator().manual_seed(3))
    lg = h(x)["logits"]
    c = x.view(7, 3, 5)
    l0 = h.fc(c[:, 0]); i0 = l0.argmax(-1)
    l1 = torch.stack([F.linear(c[b, 1], h.pos1_w[i0[b]], h.pos1_b[i0[b]]) for b in range(7)])
    i1 = l1.argmax(-1)
    l2 = torch.stack([F.linear(c[b, 2], h.pos2_w[4 * i0[b] + i1[b]], h.pos2_b[4 * i0[b] + i1[b]]) for b in range(7)])
    assert torch.allclose(lg[:, 0], l0, atol=1e-6) and torch.allclose(lg[:, 1], l1, atol=1e-6) and torch.allclose(lg[:, 2], l2, atol=1e-6)
    assert len(set(i0.tolist())) > 1                       # the fixture exercises more than one branch


# ------------------------------------------------------------------ (6)
def test_tree_exact_joint_is_the_chain_rule_product_in_outer_product_order():
    h = _head(); _randomise(h); h.eval()
    x = torch.randn(3, 15, generator=torch.Generator().manual_seed(4))
    j = h(x)["codon_joint_probs"]
    assert tuple(j.shape) == (3, 64) and torch.allclose(j.sum(-1), torch.ones(3), atol=1e-6)
    c = x.view(3, 3, 5)
    for b in range(3):
        p0 = h.fc(c[b, 0]).softmax(-1)
        for a in range(4):
            p1 = F.linear(c[b, 1], h.pos1_w[a], h.pos1_b[a]).softmax(-1)
            for k in range(4):
                p2 = F.linear(c[b, 2], h.pos2_w[a * 4 + k], h.pos2_b[a * 4 + k]).softmax(-1)
                for mm in range(4):
                    assert abs(float(j[b, a * 16 + k * 4 + mm]) - float(p0[a] * p1[k] * p2[mm])) < 1e-6


# ------------------------------------------------------------------ (7)
def test_tree_gradient_reaches_the_selected_classifiers_and_the_earlier_position():
    h = _head(); _randomise(h); h.train()
    x = torch.randn(1, 15, generator=torch.Generator().manual_seed(5))
    out = h(x); lg = out["logits"]
    i0, i1 = int(lg[0, 0].argmax()), int(lg[0, 1].argmax())
    (lg[0, 1].sum() * 0.0 + lg[0, 2].pow(2).sum()).backward()
    g1, g2 = h.pos1_w.grad.abs().sum(dim=(1, 2)), h.pos2_w.grad.abs().sum(dim=(1, 2))
    assert float(g2[4 * i0 + i1]) > 0 and all(float(g2[r]) == 0 for r in range(16) if r != 4 * i0 + i1)
    assert float(g1[i0]) > 0 and all(float(g1[r]) == 0 for r in range(4) if r != i0)     # via the position-2 ST term
    assert h.fc.weight.grad is not None and float(h.fc.weight.grad.abs().sum()) > 0      # position 0 through the ST terms
    h.zero_grad()                                                                        # position-1 ST term alone
    h(x)["logits"][0, 1].pow(2).sum().backward()
    assert h.fc.weight.grad is not None and float(h.fc.weight.grad.abs().sum()) > 0
    assert h.pos2_w.grad is None or float(h.pos2_w.grad.abs().sum()) == 0
    h.zero_grad(); h.eval()
    h(x)["logits"][0, 2].pow(2).sum().backward()
    assert h.fc.weight.grad is None or float(h.fc.weight.grad.abs().sum()) == 0          # no ST term in eval


# ------------------------------------------------------------------ (8)
@pytest.mark.parametrize("structure", _STRUCT)
def test_decode_codeword_is_the_greedy_eval_forward(structure):
    h = _head(structure); _randomise(h); h.eval()
    cw = torch.randn(9, 15, generator=torch.Generator().manual_seed(6))
    assert torch.allclose(h.decode_codeword(cw), h(cw)["logits"], atol=1e-6)


# ------------------------------------------------------------------ (9)
def test_codon_joint_uses_the_exact_joint_when_provided():
    m1 = _build(_m(codon_head_structure="tree"), seed=0)
    out = dict(_forward(m1, _inputs(), with_text=True))
    M = m1.num_codebooks
    g = torch.Generator().manual_seed(7)
    jp = torch.rand(_B, M, 64, generator=g); jp = jp / jp.sum(-1, keepdim=True)
    out["codon_joint_probs"] = jp
    crit = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", "--lambda_codon_joint", "0.03"))
    got = float(crit(outputs=out, outputs_notext=None, epoch=0)["loss_codon_joint"])
    Q = jp.mean(0); Q = Q / Q.sum(-1, keepdim=True)
    ref = float(sum((1 / 64) * (math.log(1 / 64) - math.log(max(float(Q[mm, c]), 1e-6))) for mm in range(M) for c in range(64)) / M)
    assert abs(got - ref) < 1e-5
    out["codon_joint_probs"] = None                     # absent -> the legacy product of the per-position softmaxes
    u = out["continuous_code"].float().view(_B, M, 3, 4)
    pj = (u[:, :, 0, :, None, None] * u[:, :, 1, None, :, None] * u[:, :, 2, None, None, :]).reshape(_B, M, 64)
    Q2 = pj.mean(0); Q2 = Q2 / Q2.sum(-1, keepdim=True)
    ref2 = float(sum((1 / 64) * (math.log(1 / 64) - math.log(max(float(Q2[mm, c]), 1e-6))) for mm in range(M) for c in range(64)) / M)
    assert abs(float(crit(outputs=out, outputs_notext=None, epoch=0)["loss_codon_joint"]) - ref2) < 1e-5
    assert abs(got - ref2) > 1e-3


# ------------------------------------------------------------------ (10)
@pytest.mark.parametrize("kw,match", [
    (dict(use_gumbel_softmax=True), "use_gumbel_softmax"),
    (dict(use_text_anchor=True), "use_text_anchor"),
    (dict(use_full_linear=True), "use_full_linear"),
    (dict(head_hidden_dim=8), "head_hidden_dim"),
    (dict(position_residual_adapter=True), "position_residual_adapter"),
    (dict(chunk_interleave=True), "chunk_interleave"),
])
def test_codon_head_refuses_incompatible_options(kw, match):
    base = dict(use_gumbel_softmax=False)
    base.update(kw)
    with pytest.raises(ValueError, match=match):
        MS.CodonHead(15, structure="tree", **base)


def test_model_refuses_codeword_level_codon_losses_with_a_structured_head():
    with pytest.raises(ValueError, match="codeword-level codon losses"):
        _build(_m(codon_head_structure="tree", lambda_codeword_codon_sinkhorn=0.1), seed=0)
    _build(_m(codon_head_structure="shared", lambda_codeword_codon_sinkhorn=0.1), seed=0)


# ------------------------------------------------------------------ (11)
def test_checkpoint_round_trip_restores_the_tree_head():
    m1 = _build(_m(codon_head_structure="tree"), seed=0)
    with torch.no_grad():
        for n, p in m1.named_parameters():
            if ".pos1_" in n or ".pos2_" in n:
                p.add_(0.3 * torch.randn_like(p))
    m2 = _build(_m(codon_head_structure="tree"), seed=0)
    m2.load_state_dict(m1.state_dict(), strict=True)
    m1.eval(); m2.eval()
    assert torch.equal(_forward(m1, _inputs(), with_text=False)["base_indices"], _forward(m2, _inputs(), with_text=False)["base_indices"])


# ------------------------------------------------------------------ (12)
class _Rows(torch.utils.data.Dataset):
    def __init__(self, inp):
        self.inp = inp

    def __len__(self):
        return self.inp["cached_visual_tokens_raw"].shape[0]

    def __getitem__(self, i):
        return {"cached_visual_tokens_raw": self.inp["cached_visual_tokens_raw"][i],
                "cached_visual_global": self.inp["cached_visual_global"][i], "label": torch.tensor([1, 0, 1])}


def test_extraction_encodes_with_the_tree_head():
    from extraction_siglip2 import encode_split
    m1 = _build(_m(codon_head_structure="tree"), seed=0)
    with torch.no_grad():
        for n, p in m1.named_parameters():
            if ".pos1_" in n or ".pos2_" in n:
                p.add_(0.3 * torch.randn_like(p))
    m1.eval(); inp = _inputs()
    ext = encode_split(m1, torch.utils.data.DataLoader(_Rows(inp), batch_size=_B, shuffle=False), "cpu", split_name="t")
    assert (ext["base_indices"] == _forward(m1, inp, with_text=False)["base_indices"].numpy()).all()
