"""(2026-11-19, stage V8 R6 NUL / NULG; stageV8/DESIGN_R6_NULL_GLOBAL.md, revised design C2 / C3)
--routing_dustbin_kappa: one dustbin column in every Sinkhorn router call; eligibility E and cost c_null computed ONCE per image from
the image-only student anchors (b_n = best local cost, c_null = mean + kappa * std over valid patches, correction 0, detached), passed
unchanged to the teacher, student and deployment calls; the null log-kernel is -c_null / eps on eligible patches and a finite -1e4
elsewhere (plan exactly 0 there, finite gradients); free column marginal. --null_to_global: g' = (1 - w) g + w z_null.
Checks (supervision audit_R6_null_design items 3-5): supervision's counterexample with and without E; independent hand Sinkhorn;
all-ineligible -> the 4 local columns equal the CURRENT plan exactly and null 0 with finite backward; partly eligible forward /
backward; this plan's own row mass kept through the masks; one E for teacher / student / deployment; 5-column distillation both
targets (a 4-column target raises); local pooling excludes the null; NULG exact at w = 0 and reaches the value tokens; validator.
Run with GDNA_NUM_SEMANTIC_PARTS=5."""
from __future__ import annotations

import pytest
import torch

from config import Config
from loss_siglip2 import DNACodonHashLoss
from models.semantic_router import SemanticSinkhornRouter, _log_sinkhorn
from train_siglip2 import _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _N, _build, _forward, _inputs, _model_args  # noqa: E402


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    b = dict(axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
             free_router="anchors", sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0)
    b.update(kw)
    return _model_args(**b)


def _rule(keys, anchors, kappa, valid=None):
    k = torch.nn.functional.normalize(keys.float(), dim=-1); a = torch.nn.functional.normalize(anchors.float(), dim=-1)
    bn = (1.0 - torch.einsum("bnd,bmd->bnm", k, a)).min(-1).values
    v = torch.ones_like(bn, dtype=torch.bool) if valid is None else valid
    vf = v.float(); n = vf.sum(1).clamp_min(1)
    mu = (bn * vf).sum(1) / n; sd = ((((bn - mu[:, None]) ** 2) * vf).sum(1) / n).sqrt()
    c = mu + kappa * sd
    return c, v & (bn > c[:, None])


def _plan(C, c_null, elig, eps, free=True):
    """the router's own solver on a raw [N, M] cost, dustbin last (independent of the router's dustbin code path)."""
    N, M = C.shape
    lk = torch.cat([-C / eps, torch.where(elig, torch.full((N,), -c_null / eps), torch.full((N,), -1e4))[:, None]], 1)[None]
    lb = torch.log(torch.cat([torch.full((M,), 1.0 / M), torch.ones(1)]))[None]
    fm = torch.zeros(M + 1, dtype=torch.bool); fm[M] = free
    return _log_sinkhorn(lk, torch.log(torch.full((1, N), 1.0 / N)), lb, 20, eps, 1.0, 1.0, fm)[0].exp()


def _router(eps=1.0):
    return SemanticSinkhornRouter(epsilon=eps, num_iters=20)


def _toks(N=196, M=4, D=8, seed=0, perfect=False):
    g = torch.Generator().manual_seed(seed)
    anchors = torch.randn(1, M, D, generator=g)
    if perfect:                                           # every patch = anchor 0 exactly
        keys = anchors[:, :1].expand(1, N, D).clone()
    else:
        keys = torch.randn(1, N, D, generator=g)
        keys[:, : int(.8 * N)] = anchors[:, torch.arange(int(.8 * N)) % M] + 0.05 * torch.randn(1, int(.8 * N), D, generator=g)
    return keys, anchors


# ------------------------------------------------------------------ the rule and the counterexample
def test_counterexample_free_column_without_e_and_the_e_fix():
    C = torch.tensor([[0., 2, 2, 2]]).repeat(196, 1)
    raw = _plan(C, 0.0, torch.ones(196, dtype=torch.bool), 1.0)
    assert abs(float((raw[:, 4] / raw.sum(1)).mean()) - 0.7691) < 1e-3      # supervision's number: free null wins although local fits
    keys, anchors = _toks(perfect=True)
    c, E = _rule(keys, anchors, 1.0)
    assert not bool(E.any())                                                  # std 0: nobody is eligible
    out = _router()(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_a=1.0, uot_lambda_b=1.0, dustbin=(c, E))
    assert float(out["routing_matrix"][..., 4].abs().max()) == 0.0


def test_router_matches_the_hand_plan_and_all_ineligible_equals_current():
    keys, anchors = _toks(seed=1)
    c, E = _rule(keys, anchors, 1.0)
    assert 0 < int(E.sum()) < 196
    r = _router(0.5)
    out = r(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_a=1.0, uot_lambda_b=1.0, dustbin=(c, E))
    C = 1.0 - torch.nn.functional.normalize(keys, dim=-1)[0] @ torch.nn.functional.normalize(anchors, dim=-1)[0].T
    assert torch.allclose(out["routing_matrix"][0], _plan(C, float(c), E[0], 0.5), atol=1e-6)
    assert float(out["routing_matrix"][0, ~E[0], 4].abs().max()) == 0.0
    cur = r(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_a=1.0, uot_lambda_b=1.0)
    none = r(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_a=1.0, uot_lambda_b=1.0,
             dustbin=(c, torch.zeros_like(E)))
    assert torch.allclose(none["routing_matrix"][..., :4], cur["routing_matrix"], atol=1e-7)
    assert float(none["routing_matrix"][..., 4].abs().max()) == 0.0
    assert torch.allclose(none["ot_cost"], cur["ot_cost"], atol=1e-6)


@pytest.mark.parametrize("eligible", ["none", "some"])
def test_forward_backward_finite_and_row_mass_kept_through_the_masks(eligible):
    keys, anchors = _toks(seed=2); keys.requires_grad_(True); anchors = anchors.clone().requires_grad_(True)
    c, E = _rule(keys.detach(), anchors.detach(), 1.0)
    if eligible == "none":
        E = torch.zeros_like(E)
    out = _router(0.3)(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_a=1.0, uot_lambda_b=1.0, dustbin=(c, E),
                       adaptive_topp_min=0.6, adaptive_topp_max=0.95)
    P, Pp = out["routing_matrix"], out["routing_matrix_premask"]
    assert P.shape[-1] == 5 and torch.allclose(P.sum(-1), Pp.sum(-1), atol=1e-6)          # this plan's own row mass
    (out["ot_cost"].sum() + out["semantic_visual_tokens"].sum()).backward()
    assert torch.isfinite(keys.grad).all() and torch.isfinite(anchors.grad).all() and float(keys.grad.abs().sum()) > 0
    if eligible == "some":
        assert float(P[..., 4].sum()) > 0


def test_refusals_inside_the_router():
    keys, anchors = _toks(seed=3); c, E = _rule(keys, anchors, 1.0)
    with pytest.raises(ValueError, match="dustbin is not combined"):
        _router()(visual_tokens=keys, text_part_tokens=anchors, uot_lambda_b=1.0, dustbin=(c, E), sparse_ot_gamma=1.0)


# ------------------------------------------------------------------ the model
def _spy(model):
    calls = []; orig = model.router.forward

    def rec(**kw):
        calls.append(kw); return orig(**kw)
    model.router.forward = rec
    return calls


def test_one_e_for_teacher_student_and_deployment_and_the_rule():
    m = _build(_margs(routing_dustbin_kappa=1e-3)); calls = _spy(m)
    o = _forward(m, _inputs(1), with_text=True)
    assert len(calls) == 2                                                  # teacher + the existing student call, no extra forward
    (c0, e0), (c1, e1) = calls[0]["dustbin"], calls[1]["dustbin"]
    assert c0 is c1 and e0 is e1
    c_ref, e_ref = _rule(calls[1]["visual_tokens"], calls[1]["text_part_tokens"], 1e-3)    # student call carries the student anchors
    assert torch.allclose(c0, c_ref, atol=1e-6) and torch.equal(e0, e_ref)
    for k in ("routing_matrix_premask", "free_plan_premask", "routing_matrix_with_null"):
        assert tuple(o[k].shape) == (_B, _N, 5), k
    assert tuple(o["local_routing_matrix"].shape) == (_B, _N, 4)
    assert torch.equal(o["local_routing_matrix"], o["routing_matrix_with_null"][..., :4])
    m.eval(); calls.clear(); o2 = _forward(m, _inputs(1), with_text=False)
    assert o2["routing_mode"] == "free_router" and len(calls) == 1 and tuple(o2["routing_matrix_with_null"].shape) == (_B, _N, 5)
    c2, e2 = _rule(calls[0]["visual_tokens"], calls[0]["text_part_tokens"], 1e-3)
    assert torch.equal(calls[0]["dustbin"][1], e2)


def test_local_pooling_excludes_the_null_and_default_model_has_no_null():
    m = _build(_margs(routing_dustbin_kappa=1e-3)); o = _forward(m, _inputs(2), with_text=True)
    P = o["local_routing_matrix"]; v = o["visual_tokens"]
    ref = torch.bmm(P.transpose(1, 2), v) / P.sum(1).clamp_min(1e-6).unsqueeze(-1)
    assert torch.allclose(o["semantic_visual_tokens"][:, 1:], ref, atol=1e-6)
    d = _forward(_build(_margs()), _inputs(2), with_text=True)
    assert not any("null" in k for k in d) and tuple(d["routing_matrix_premask"].shape) == (_B, _N, 4)


def test_distillation_reads_five_columns_for_both_targets():
    m = _build(_margs(routing_dustbin_kappa=1e-3)); o = _forward(m, _inputs(3), with_text=True)
    for tgt in ("premask", "postmask"):
        c = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", "--free_router", "anchors", "--lambda_plan_distill", "1.0",
                                   "--plan_distill_target", tgt))
        r = c(outputs=o, outputs_view2=o, epoch=0)
        assert torch.isfinite(r["loss_plan_distill"])
    bad = dict(o); bad["routing_matrix_with_null"] = o["local_routing_matrix"]                 # a 4-column teacher must raise
    c = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", "--free_router", "anchors", "--lambda_plan_distill", "1.0",
                               "--plan_distill_target", "postmask"))
    with pytest.raises(ValueError, match="free_plan_premask"):
        c(outputs=bad, outputs_view2=bad, epoch=0)


def test_nulg_is_exact_at_zero_and_reaches_the_value_tokens():
    base = _forward(_build(_margs(routing_dustbin_kappa=1e6), seed=4), _inputs(5), with_text=True)
    zero = _forward(_build(_margs(routing_dustbin_kappa=1e6, null_to_global=True), seed=4), _inputs(5), with_text=True)
    assert float(zero["routing_null_share"].abs().max()) == 0.0
    assert torch.equal(zero["global_visual_token"], base["global_visual_token"])
    assert torch.equal(zero["semantic_visual_tokens"], base["semantic_visual_tokens"])
    m = _build(_margs(routing_dustbin_kappa=1e-3, null_to_global=True), seed=4); o = _forward(m, _inputs(5), with_text=True)
    w = o["routing_null_global_weight"]; assert float(w.max()) > 0
    assert torch.equal(o["semantic_visual_tokens"][:, 0], o["global_visual_token"])
    g = torch.autograd.grad(o["global_visual_token"].sum(), [p for p in m.visual_adapter.parameters() if p.requires_grad], allow_unused=True)
    assert sum(float(x.abs().sum()) for x in g if x is not None) > 0
    n = _build(_margs(routing_dustbin_kappa=1e-3), seed=4); on = _forward(n, _inputs(5), with_text=True)
    g0 = torch.autograd.grad(on["global_visual_token"].sum(), [p for p in n.visual_adapter.parameters() if p.requires_grad], allow_unused=True)
    assert all(x is None or float(x.abs().sum()) == 0 for x in g0)                         # NUL: global does not read the patches


def test_validator_and_parser():
    a = _args(); assert a.routing_dustbin_kappa is None and a.null_to_global is False
    ok = ("--c_global_source", "siglip2_global", "--free_router", "anchors", "--lambda_plan_distill", "1.0", "--routing_dustbin_kappa", "1.0")
    _validate_cibhash_path_args(_args(*ok)); _validate_cibhash_path_args(_args(*ok, "--null_to_global"))
    for argv, needle in ((("--null_to_global",), "needs --routing_dustbin_kappa"),
                         (("--routing_dustbin_kappa", "1.0"), "free_router anchors"),
                         ((*ok, "--use_null_centroid"), "use_null_centroid"),
                         ((*ok[:-1], "0"), "must be > 0"),
                         ((*ok, "--routing_hard"), "routing_hard")):
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(_args(*argv))
