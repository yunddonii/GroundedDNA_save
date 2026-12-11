"""(2026-12-09, stage TK) entropy-adaptive top-k routing mask (contract v1, review_20261207/topp_fix_design.md).

k_n = clamp(floor(exp(H(q_n)) + .5), 1, M); keep the k_n largest slots (ties -> lower slot index); the row keeps its mass
(target_row_sum, undetached); rows with mass <= 1e-12 unchanged; non-finite or negative input refused. Default off = unchanged.
"""
from __future__ import annotations

import ast
import inspect
import math

import pytest
import torch
import torch.nn.functional as F

import model_siglip2 as MS
import train_siglip2
from config import Config
from models.semantic_router import SemanticSinkhornRouter, entropy_adaptive_topk_mask
from train_siglip2 import _validate_entropy_topk_args, _validate_free_router_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

KW = dict(epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=1.0)


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _mask(rows, target=None):
    P = torch.tensor(rows, dtype=torch.float32)
    t = P.sum(-1, keepdim=True) if target is None else torch.tensor(target, dtype=torch.float32)
    return entropy_adaptive_topk_mask(P, t)


def _H(row):
    s = sum(row)
    return -sum((x / s) * math.log(x / s) for x in row if x > 0)


def _k_ref(row):
    return max(1, min(len(row), math.floor(math.exp(_H(row)) + 0.5)))


# ------------------------------------------------------------------ parser
def test_parser_default_and_flag():
    assert _args().routing_entropy_adaptive_topk is False
    assert _args("--routing_entropy_adaptive_topk").routing_entropy_adaptive_topk is True


# ------------------------------------------------------------------ the boundary table of contract v1
BOUNDARY = [
    ([1.0, 0.0, 0.0, 0.0], 1), ([0.9, 0.05, 0.05, 0.0], 1), ([0.8, 0.2, 0.0, 0.0], 2), ([0.7, 0.1, 0.1, 0.1], 3),
    ([0.45, 0.45, 0.05, 0.05], 3), ([0.5, 1 / 6, 1 / 6, 1 / 6], 3), ([0.4, 0.3, 0.2, 0.1], 4), ([0.25, 0.25, 0.25, 0.25], 4),
]


@pytest.mark.parametrize("row,k", BOUNDARY)
def test_boundary_rows_keep_the_contract_count(row, k):
    P, kk = _mask([row])
    assert int(kk[0]) == k == _k_ref(row)
    kept = (P[0] > 0).nonzero().flatten().tolist()
    order = sorted(range(4), key=lambda i: (-row[i], i))
    want = sorted(i for i in order[:k] if row[i] > 0)
    assert sorted(kept) == want
    assert torch.allclose(P.sum(-1), torch.tensor([sum(row)]), atol=1e-6)


def test_scaled_rows_give_the_same_count_and_keep_their_mass():
    rows = [[x * 0.013 for x in r] for r, _k in BOUNDARY]
    P, kk = _mask(rows)
    assert kk.tolist() == [k for _r, k in BOUNDARY]
    assert torch.allclose(P.sum(-1), torch.tensor([sum(r) for r in rows]), rtol=1e-5)


def test_ties_keep_the_lower_slot_index():
    P, kk = _mask([[0.4, 0.4, 0.1, 0.1], [0.1, 0.1, 0.4, 0.4], [0.1, 0.4, 0.1, 0.4]])
    assert kk.tolist() == [3, 3, 3]                                    # H = 1.194 -> exp 3.30 -> 3
    assert (P > 0).tolist() == [[True, True, True, False], [True, False, True, True], [True, True, False, True]]


def test_rows_below_the_mass_floor_are_unchanged():
    rows = [[0.0, 0.0, 0.0, 0.0], [1e-13, 0.0, 0.0, 0.0], [0.7, 0.1, 0.1, 0.1]]
    P_in = torch.tensor(rows, dtype=torch.float32)
    P, kk = entropy_adaptive_topk_mask(P_in, P_in.sum(-1, keepdim=True).clamp_min(1e-12))
    assert torch.equal(P[:2], P_in[:2]) and kk.tolist() == [0, 0, 3]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1])
def test_non_finite_or_negative_input_is_refused(bad):
    with pytest.raises(ValueError, match="entropy_adaptive_topk"):
        _mask([[0.5, 0.3, 0.2, bad]])


def test_count_is_monotone_in_entropy_on_random_rows_and_matches_an_independent_float64_count():
    g = torch.Generator().manual_seed(7)
    for alpha in (0.1, 0.3, 1.0, 3.0):
        P = torch.distributions.Dirichlet(torch.full((4,), alpha)).sample((20000,))
        _, k = entropy_adaptive_topk_mask(P, P.sum(-1, keepdim=True))
        q = P.double() / P.double().sum(-1, keepdim=True)
        H = -(q * q.clamp_min(1e-300).log()).sum(-1)
        ref = torch.floor(torch.exp(H) + 0.5).clamp(1, 4).long()
        near = (torch.exp(H) - torch.floor(torch.exp(H)) - 0.5).abs() < 1e-5      # float32 rounding window at a boundary
        assert torch.equal(k[~near], ref[~near])
        order = torch.argsort(H)
        assert bool((k[order][1:] >= k[order][:-1]).all())                         # H_a <= H_b  =>  k_a <= k_b
        assert set(k.tolist()) <= {1, 2, 3, 4}
    del g


def test_masked_rows_keep_the_given_target_mass_and_only_the_top_k():
    g = torch.Generator().manual_seed(3)
    P = torch.rand(6, 9, 4, generator=g) ** 3
    target = P.sum(-1, keepdim=True) * 0.8                             # UOT: a row may carry less than a_n
    out, k = entropy_adaptive_topk_mask(P, target)
    assert torch.allclose(out.sum(-1, keepdim=True), target, rtol=1e-5)
    assert torch.equal((out > 0).sum(-1), k)
    srt = torch.sort(P, dim=-1, descending=True, stable=True).values
    kth = srt.gather(-1, (k - 1).unsqueeze(-1))
    assert bool(((out > 0) <= (P >= kth)).all())


def test_a_live_row_just_above_the_floor_keeps_its_full_target_mass_and_a_finite_gradient():
    # (supervision groundeddna-20, 12-09) r = 1.1e-12, q = (.7, .1, .1, .1): k = 3, retained mass .99e-12 < 1e-12
    P = (torch.tensor([[0.7, 0.1, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64) * 1.1e-12).requires_grad_(True)
    target = P.sum(-1, keepdim=True).detach().clone()
    target[1] = 1.0                                                      # a zero row stays zero whatever its target
    out, k = entropy_adaptive_topk_mask(P, target)
    assert k.tolist() == [3, 0]
    assert math.isclose(float(out[0].sum()), 1.1e-12, rel_tol=1e-12)
    assert torch.equal(out[1], torch.zeros(4, dtype=torch.float64))
    (out * torch.arange(1.0, 5.0, dtype=torch.float64)).sum().backward()
    assert bool(torch.isfinite(P.grad).all())


def test_dropped_entries_keep_a_gradient_path_through_the_row_mass():
    P = torch.tensor([[0.7, 0.1, 0.1, 0.1]], requires_grad=True)
    out, k = entropy_adaptive_topk_mask(P, P.sum(-1, keepdim=True))
    assert int(k[0]) == 3 and float(out[0, 3]) == 0.0
    (out * torch.tensor([[1.0, 2.0, 3.0, 4.0]])).sum().backward()
    assert P.grad is not None and float(P.grad[0, 3].abs()) > 0.0


# ------------------------------------------------------------------ router
def _rin(B=3, N=40, M=4, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, D, generator=g), torch.randn(B, M, D, generator=g)


def _router():
    return SemanticSinkhornRouter(epsilon=0.05, num_iters=20)


def test_router_default_path_unchanged():
    r = _router(); v, t = _rin()
    o1 = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=0.6, adaptive_topp_max=0.95, **KW)
    o2 = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=0.6, adaptive_topp_max=0.95, entropy_adaptive_topk=False, **KW)
    for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost"):
        assert torch.equal(o1[k], o2[k]), k


def test_router_mask_follows_the_premask_entropy_and_keeps_row_mass():
    r = _router(); v, t = _rin(seed=5)
    o0 = r(visual_tokens=v, text_part_tokens=t, **KW)
    o = r(visual_tokens=v, text_part_tokens=t, entropy_adaptive_topk=True, **KW)
    pre = o["routing_matrix_premask"]
    assert torch.equal(pre, o0["routing_matrix_premask"]) and torch.equal(pre, o0["routing_matrix"])
    q = pre.double() / pre.double().sum(-1, keepdim=True)
    H = -(q * q.clamp_min(1e-300).log()).sum(-1)
    ref = torch.floor(torch.exp(H) + 0.5).clamp(1, 4).long()
    near = (torch.exp(H) - torch.floor(torch.exp(H)) - 0.5).abs() < 1e-5
    got = (o["routing_matrix"] > 0).sum(-1)
    assert torch.equal(got[~near], ref[~near]) and bool((ref < 4).any())
    assert torch.allclose(o["routing_matrix"].sum(-1), pre.sum(-1), rtol=1e-5)
    assert not torch.equal(o["semantic_visual_tokens"], o0["semantic_visual_tokens"])


@pytest.mark.parametrize("extra", [
    dict(topk_per_patch=2), dict(topp_per_patch=0.8), dict(ambiguity_topk_threshold=0.5),
    dict(adaptive_topp_min=0.6, adaptive_topp_max=0.95), dict(perplexity_topk=True), dict(codebook_choice_capacity=1.0),
    dict(sparse_ot_gamma=2.0),
])
def test_router_refuses_other_masks(extra):
    r = _router(); v, t = _rin()
    with pytest.raises(ValueError, match="entropy_adaptive_topk does not combine"):
        r(visual_tokens=v, text_part_tokens=t, entropy_adaptive_topk=True, **KW, **extra)


# ------------------------------------------------------------------ model
def _margs(**kw):
    base = dict(sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0, sinkhorn_epsilon_init=1.0, sinkhorn_epsilon_final=0.1,
                sinkhorn_schedule_horizon=5, lambda_wasserstein=0.05, adapter_dropout=0.0, axis_center="anchors")
    base.update(kw)
    return _model_args(**base)


def _record_router(model):
    calls = []
    orig = model.router.forward

    def rec(**kw):
        calls.append(dict(kw))
        return orig(**kw)
    model.router.forward = rec
    return calls


def test_model_default_unchanged():
    a = _build(_margs(routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95), seed=0)
    b = _build(_margs(routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                      routing_entropy_adaptive_topk=False), seed=0)
    inp = _inputs(3)
    oa, ob = _forward(a, inp, with_text=True), _forward(b, inp, with_text=True)
    for k in ("semantic_visual_tokens", "local_routing_matrix", "ot_cost", "codebook_indices"):
        assert torch.equal(oa[k], ob[k]), k


def test_model_passes_the_flag_on_teacher_student_and_deployment_calls():
    m = _build(_margs(routing_entropy_adaptive_topk=True, free_router="anchors"), seed=0)
    calls = _record_router(m)
    m.train(); _forward(m, _inputs(3), with_text=True)
    assert len(calls) == 2 and all(c.get("entropy_adaptive_topk") is True for c in calls)
    assert all("adaptive_topp_min" not in c for c in calls)
    calls.clear(); m.eval()
    with torch.no_grad():
        out = _forward(m, _inputs(3), with_text=False)
    assert calls and all(c.get("entropy_adaptive_topk") is True for c in calls)
    P = out["local_routing_matrix"]
    assert bool(((P > 0).sum(-1) >= 1).all())
    del m.router.forward


def test_model_refuses_the_flag_with_an_active_top_p_mask():
    m = _build(_margs(routing_entropy_adaptive_topk=True, routing_adaptive_topp=True,
                      routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95), seed=0)
    with pytest.raises(ValueError, match="add --no_routing_adaptive_topp"):
        _forward(m, _inputs(3), with_text=True)


def test_model_accepts_the_flag_with_the_top_p_mask_switched_off():
    m = _build(_margs(routing_entropy_adaptive_topk=True, routing_adaptive_topp=True, no_routing_adaptive_topp=True,
                      routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95), seed=0)
    assert m.routing_adaptive_topp is False
    calls = _record_router(m)
    _forward(m, _inputs(3), with_text=True)
    assert calls and all(c.get("entropy_adaptive_topk") is True and "adaptive_topp_min" not in c for c in calls)
    del m.router.forward


def test_model_refuses_a_non_sinkhorn_router():
    with pytest.raises(ValueError, match="needs --router_type sinkhorn"):
        _build(_margs(routing_entropy_adaptive_topk=True, router_type="attention"), seed=0)


# ------------------------------------------------------------------ startup validator
_ARM = ("--routing_adaptive_topp", "--no_routing_adaptive_topp", "--routing_entropy_adaptive_topk")


def test_validator_passes_defaults_and_the_arm():
    _validate_entropy_topk_args(_args())
    _validate_entropy_topk_args(_args("--routing_adaptive_topp"))
    _validate_entropy_topk_args(_args(*_ARM))
    _validate_entropy_topk_args(_args("--routing_entropy_adaptive_topk"))


@pytest.mark.parametrize("argv,needle", [
    (("--routing_adaptive_topp", "--routing_entropy_adaptive_topk"), "add --no_routing_adaptive_topp"),
    (_ARM + ("--routing_perplexity_topk",), "--routing_perplexity_topk"),
    (_ARM + ("--routing_topk", "2"), "--routing_topk"),
    (_ARM + ("--routing_topp", "0.8"), "--routing_topp"),
    (_ARM + ("--routing_ambiguity_topk",), "--routing_ambiguity_topk"),
    (_ARM + ("--routing_codebook_choice",), "--routing_codebook_choice"),
    (_ARM + ("--routing_sparse_ot_gamma_per_eps", "400"), "--routing_sparse_ot_gamma_per_eps"),
    (_ARM + ("--routing_dustbin_kappa", "1.0"), "--routing_dustbin_kappa"),
    (_ARM + ("--router_type", "attention"), "needs --router_type sinkhorn"),
])
def test_validator_refusals(argv, needle):
    with pytest.raises(ValueError, match=needle.replace("-", r"\-")):
        _validate_entropy_topk_args(_args(*argv))


def test_postmask_target_accepts_the_entropy_mask_as_its_routing_mask():
    base = ("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask")
    with pytest.raises(ValueError, match="needs a routing mask"):
        _validate_free_router_args(_args(*base))
    _validate_free_router_args(_args(*base, "--routing_entropy_adaptive_topk"))


def test_main_calls_the_validator_after_the_ek_validator_and_before_the_seed_and_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main))
    named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_entropy_topk_args", [])) == 1
    me = named["_validate_entropy_topk_args"][0]
    assert min(named["_validate_ek_args"]) < me < min(named["set_random_seed"])
    assert me < min(named["SigLIP2SemanticOTModel"])


def test_router_forward_signature_default_is_off():
    p = inspect.signature(SemanticSinkhornRouter.forward).parameters["entropy_adaptive_topk"]
    assert p.default is False
    assert MS.SigLIP2SemanticOTModel is not None
