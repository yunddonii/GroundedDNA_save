"""(2026-12-09, stage TR) full-range signal for the confidence-adaptive top-p mask (router block 4e).

With --routing_adaptive_topp_full_range the max-probability signal is divided by its range: s = (1 - q_max) / (1 - 1/M) in [0, 1],
tau = tau_min + s (tau_max - tau_min). A one-hot row gets tau_min, a uniform row gets tau_max. Everything else in block 4e is
unchanged (sort, keep while the mass before a slot is < tau, top slot always kept, row mass restored). Default off = unchanged.
"""
from __future__ import annotations

import ast
import inspect

import pytest
import torch

import model_siglip2 as MS
import train_siglip2
from config import Config
from models.semantic_router import SemanticSinkhornRouter
from train_siglip2 import _build_active_loss_types, _validate_topp_range_args

from tests.test_stage_tk import KW, _margs, _record_router, _rin, _router  # noqa: E402
from tests.test_train_routing_mode import _build, _forward, _inputs  # noqa: E402

WIN = {"coco": (0.6, 0.95), "nus": (0.4, 0.8)}


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _ref_keep(pre, lo, hi, full_range):
    """independent float64 reference of block 4e: kept-slot mask and a near-boundary flag per row."""
    q = pre.double() / pre.double().sum(-1, keepdim=True)
    M = q.shape[-1]
    s = 1.0 - q.max(-1, keepdim=True).values
    if full_range:
        s = s / (1.0 - 1.0 / M)
    s = s.clamp(0.0, 1.0)
    tau = lo + s * (hi - lo)
    srt, idx = q.sort(-1, descending=True)
    prev = torch.cat([torch.zeros_like(srt[..., :1]), srt.cumsum(-1)[..., :-1]], -1)
    keep_sorted = prev < tau
    keep_sorted[..., 0] = True
    near = ((prev - tau).abs() < 1e-5)[..., 1:].any(-1)
    keep = torch.zeros_like(q, dtype=torch.bool).scatter_(-1, idx, keep_sorted)
    return keep, near, tau.squeeze(-1)


# ------------------------------------------------------------------ parser
def test_parser_default_and_flag():
    assert _args().routing_adaptive_topp_full_range is False
    assert _args("--routing_adaptive_topp_full_range").routing_adaptive_topp_full_range is True


def test_router_forward_signature_default_is_off():
    p = inspect.signature(SemanticSinkhornRouter.forward).parameters["adaptive_topp_full_range"]
    assert p.default is False


# ------------------------------------------------------------------ router
@pytest.mark.parametrize("ds", ["coco", "nus"])
def test_router_default_path_unchanged(ds):
    lo, hi = WIN[ds]
    r = _router(); v, t = _rin(seed=1)
    o1 = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, **KW)
    o2 = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, adaptive_topp_full_range=False, **KW)
    for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost"):
        assert torch.equal(o1[k], o2[k]), k


@pytest.mark.parametrize("ds,seed", [("coco", 3), ("nus", 3), ("coco", 7), ("nus", 7)])
def test_router_mask_matches_the_reference_and_keeps_at_least_the_old_slots(ds, seed):
    lo, hi = WIN[ds]
    r = _router(); v, t = _rin(B=4, N=60, seed=seed)
    old = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, **KW)
    new = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, adaptive_topp_full_range=True, **KW)
    pre = new["routing_matrix_premask"]
    assert torch.equal(pre, old["routing_matrix_premask"])
    keep_new, near_new, tau_new = _ref_keep(pre, lo, hi, True)
    keep_old, near_old, tau_old = _ref_keep(pre, lo, hi, False)
    got_new, got_old = new["routing_matrix"] > 0, old["routing_matrix"] > 0
    ok = ~(near_new | near_old)
    assert torch.equal(got_new[ok], keep_new[ok]) and torch.equal(got_old[ok], keep_old[ok])
    assert bool((tau_new >= tau_old - 1e-12).all())                              # the threshold only rises
    k_new, k_old = got_new.sum(-1), got_old.sum(-1)
    assert bool((k_new >= k_old).all()) and bool((k_new > k_old).any())         # same or more slots, more somewhere
    assert bool((got_new | ~got_old).all())                                     # the old kept set stays kept
    assert torch.allclose(new["routing_matrix"].sum(-1), pre.sum(-1), rtol=1e-5)


def _uniform_inputs(B=2, N=10, D=8):
    g = torch.Generator().manual_seed(0)
    v = torch.randn(B, N, D, generator=g)
    t = torch.randn(B, 1, D, generator=g).expand(B, 4, D).contiguous()        # four identical slots -> uniform rows
    return v, t


@pytest.mark.parametrize("ds,k_old,k_new", [("nus", 3, 4), ("coco", 4, 4)])
def test_uniform_rows_reach_tau_max(ds, k_old, k_new):
    lo, hi = WIN[ds]
    r = _router(); v, t = _uniform_inputs()
    old = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, **KW)
    new = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, adaptive_topp_full_range=True, **KW)
    pre = new["routing_matrix_premask"]
    q = pre / pre.sum(-1, keepdim=True)
    assert torch.allclose(q, torch.full_like(q, 0.25), atol=1e-5)
    assert bool(((old["routing_matrix"] > 0).sum(-1) == k_old).all())
    assert bool(((new["routing_matrix"] > 0).sum(-1) == k_new).all())


@pytest.mark.parametrize("extra,needle", [
    (dict(), "needs the adaptive top-p window"),
    (dict(adaptive_topp_min=0.6), "needs the adaptive top-p window"),
    (dict(adaptive_topp_min=0.9, adaptive_topp_max=0.6), "the window would be ignored"),
    (dict(adaptive_topp_min=0.6, adaptive_topp_max=1.0), "the window would be ignored"),
    (dict(adaptive_topp_min=0.6, adaptive_topp_max=0.95, adaptive_topp_use_entropy=True), "already on \\[0, 1\\]"),
])
def test_router_refusals(extra, needle):
    r = _router(); v, t = _rin()
    with pytest.raises(ValueError, match=needle):
        r(visual_tokens=v, text_part_tokens=t, adaptive_topp_full_range=True, **KW, **extra)


# ------------------------------------------------------------------ model
_TOPP = dict(routing_adaptive_topp=True, routing_adaptive_topp_min=0.4, routing_adaptive_topp_max=0.8)


def test_model_default_unchanged():
    a = _build(_margs(**_TOPP), seed=0)
    b = _build(_margs(**_TOPP, routing_adaptive_topp_full_range=False), seed=0)
    inp = _inputs(3)
    oa, ob = _forward(a, inp, with_text=True), _forward(b, inp, with_text=True)
    for k in ("semantic_visual_tokens", "local_routing_matrix", "ot_cost", "codebook_indices"):
        assert torch.equal(oa[k], ob[k]), k
    assert "routing_fraction_all_slots" not in oa


def test_model_passes_the_flag_on_teacher_student_and_deployment_calls():
    m = _build(_margs(**_TOPP, routing_adaptive_topp_full_range=True, free_router="anchors"), seed=0)
    calls = _record_router(m)
    m.train(); out = _forward(m, _inputs(3), with_text=True)
    assert len(calls) == 2 and all(c.get("adaptive_topp_full_range") is True and c.get("adaptive_topp_max") == 0.8 for c in calls)
    f = float(out["routing_fraction_all_slots"])
    k = (out["local_routing_matrix"] > 0).sum(-1)
    assert abs(f - float((k >= 4).float().mean())) < 1e-6
    calls.clear(); m.eval()
    with torch.no_grad():
        out = _forward(m, _inputs(3), with_text=False)
    assert calls and all(c.get("adaptive_topp_full_range") is True for c in calls)
    assert "routing_fraction_all_slots" in out
    del m.router.forward


def test_model_without_the_flag_never_passes_the_kwarg():
    m = _build(_margs(**_TOPP, free_router="anchors"), seed=0)
    calls = _record_router(m)
    m.train(); _forward(m, _inputs(3), with_text=True)
    m.eval()
    with torch.no_grad():
        _forward(m, _inputs(3), with_text=False)
    assert calls and all("adaptive_topp_full_range" not in c for c in calls)
    del m.router.forward


@pytest.mark.parametrize("kw,needle", [
    (dict(routing_adaptive_topp_full_range=True), "needs the active confidence-adaptive top-p mask"),
    (dict(**_TOPP, no_routing_adaptive_topp=True, routing_adaptive_topp_full_range=True), "needs the active"),
    (dict(**_TOPP, routing_adaptive_topp_entropy=True, routing_adaptive_topp_full_range=True), "not to"),
    (dict(**_TOPP, routing_adaptive_topp_full_range=True, router_type="attention"), "needs --router_type sinkhorn"),
])
def test_model_refusals(kw, needle):
    with pytest.raises(ValueError, match=needle):
        _build(_margs(**kw), seed=0)


# ------------------------------------------------------------------ startup validator and log keys
_ARM = ("--routing_adaptive_topp", "--routing_adaptive_topp_min", "0.4", "--routing_adaptive_topp_max", "0.8",
        "--routing_adaptive_topp_full_range")


def test_validator_passes_defaults_and_the_arm():
    _validate_topp_range_args(_args())
    _validate_topp_range_args(_args("--routing_adaptive_topp"))
    _validate_topp_range_args(_args(*_ARM))


@pytest.mark.parametrize("argv,needle", [
    (("--routing_adaptive_topp_full_range",), "needs the active top-p mask"),
    (_ARM + ("--no_routing_adaptive_topp",), "needs the active top-p mask"),
    (_ARM + ("--routing_adaptive_topp_entropy",), "not to --routing_adaptive_topp_entropy"),
    (_ARM + ("--router_type", "attention"), "needs --router_type sinkhorn"),
    (_ARM + ("--routing_adaptive_topp_max", "1.0"), "got 0.4, 1.0"),
    (_ARM + ("--routing_adaptive_topp_min", "0.9"), "got 0.9, 0.8"),
    (_ARM + ("--routing_entropy_adaptive_topk",), "--routing_entropy_adaptive_topk"),
    (_ARM + ("--routing_perplexity_topk",), "--routing_perplexity_topk"),
    (_ARM + ("--routing_sparse_ot_gamma_per_eps", "400"), "--routing_sparse_ot_gamma_per_eps"),
    (_ARM + ("--routing_sparse_ot_gamma_per_eps", "400", "--routing_sparse_ot_teacher_only"), "--routing_sparse_ot_teacher_only"),
])
def test_validator_refusals(argv, needle):
    with pytest.raises(ValueError, match=needle.replace("-", r"\-").replace(".", r"\.")):
        _validate_topp_range_args(_args(*argv))


def test_log_column_only_with_the_flag():
    assert "routing_fraction_all_slots" not in _build_active_loss_types(_args("--routing_adaptive_topp"))
    keys = _build_active_loss_types(_args(*_ARM))
    assert "routing_fraction_all_slots" in keys and keys.index("routing_fraction_all_slots") > keys.index("routing_fraction_top1")


def test_main_calls_the_validator_after_the_tk_validator_and_before_the_seed_and_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main))
    named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_topp_range_args", [])) == 1
    me = named["_validate_topp_range_args"][0]
    assert min(named["_validate_entropy_topk_args"]) < me < min(named["set_random_seed"])
    assert me < min(named["SigLIP2SemanticOTModel"])
    assert MS.SigLIP2SemanticOTModel is not None
