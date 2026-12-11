"""(2026-11-23, stage V8 R7 arm HPL; stageV8/DESIGN_R7_HARDPOOL_SLOTDEC.md + Amendment 1)
--routing_pool_mode hard_top1 = hard pooling + empty-slot soft fallback, at the pooling step only:
  H[n, m] = row mass r_n if m is the first argmax of the post-mask plan row and r_n > 0, else 0; the forward value of the
  pooling weights is H, the gradient is the straight-through surrogate dW/dP = I; a slot of an image that receives no patch
  keeps the soft token. The plan, the Wasserstein cost, the mask and the distillation inputs are untouched.
Checks (audit_R7_design item 5): hand fixture (row mass, tie, zero row, empty slot, per-axis statistics); fallback token and
gradient; surrogate gradient formula; all-zero plan finite; plan / OT / distillation inputs equal to soft mode on the same
state; the same pooling in train and eval for the same plan; default-off identity; validator; log keys.
Run with GDNA_NUM_SEMANTIC_PARTS=5."""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from config import Config
from train_siglip2 import _build_active_loss_types, _validate_r7_args

from tests.test_train_routing_mode import _B, _N, _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

L = 4


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    b = dict(adapter_dropout=0.0, codebook_update="ema", axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6,
             routing_adaptive_topp_max=0.95, free_router="anchors", sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0)
    b.update(kw)
    return _model_args(**b)


def _crafted():
    """[B = 4, N = 3, L = 4] post-mask plans.
    image 0: row 0 -> slot 1 (mass 1.0); row 1 ties slots 0 and 1 -> slot 0 (first index, mass 1.0); row 2 has zero mass.
    image 1: every row -> slot 3; image 2: all zero; image 3: rows -> slots 0, 1, 2 with different row masses."""
    P = torch.zeros(_B, _N, L)
    P[0, 0] = torch.tensor([.2, .5, .3, .0]); P[0, 1] = torch.tensor([.4, .4, .1, .1])
    P[1, 0] = torch.tensor([.1, .0, .0, .6]); P[1, 1] = torch.tensor([.0, .2, .0, .3]); P[1, 2] = torch.tensor([.0, .0, .1, .9])
    P[3, 0] = torch.tensor([.9, .1, .0, .0]); P[3, 1] = torch.tensor([.0, .3, .1, .0]); P[3, 2] = torch.tensor([.1, .1, 1.8, .0])
    return P


def _with_plan(model, P, *, with_text, seed=7):
    """one forward whose router returns the given plan as routing_matrix (everything else from the real router)."""
    orig = model.router.forward
    calls = []

    def fake(**kw):
        r = orig(**kw)
        if not calls:                                   # the first call is this forward's own plan (teacher or deployment)
            r = dict(r); r["routing_matrix"] = P
        calls.append(1)
        return r

    with mock.patch.object(model.router, "forward", side_effect=fake):
        return _forward(model, _inputs(), with_text=with_text, seed=seed)


def _reference(P, v):
    """independent loops: (tokens [B, L, D], empty [B, L], share [B, L], moved [B])."""
    B, N, Ls = P.shape; D = v.shape[-1]
    z = torch.zeros(B, Ls, D); empty = torch.zeros(B, Ls, dtype=torch.bool); share = torch.zeros(B, Ls); moved = torch.zeros(B)
    for b in range(B):
        won = [[] for _ in range(Ls)]; rows = 0; top_mass = 0.0; tot = 0.0
        for n in range(N):
            r = float(P[b, n].sum())
            if r > 0:
                m = max(range(Ls), key=lambda j: (float(P[b, n, j]), -j))          # first index on ties
                won[m].append((n, r)); rows += 1; top_mass += float(P[b, n].max()); tot += r
        for m in range(Ls):
            if won[m]:
                z[b, m] = sum(r * v[b, n] for n, r in won[m]) / sum(r for _, r in won[m])
            else:
                empty[b, m] = True
                den = float(P[b, :, m].sum())
                z[b, m] = (P[b, :, m, None] * v[b]).sum(0) / max(den, 1e-6)        # the soft token
            share[b, m] = len(won[m]) / max(rows, 1)
        moved[b] = 1.0 - top_mass / max(tot, 1e-12)
    return z, empty, share, moved


@pytest.fixture(scope="module")
def hard_model():
    return _build(_margs(routing_pool_mode="hard_top1"))


def test_parser_default_is_soft_and_choices_are_closed():
    assert _args().routing_pool_mode == "soft"
    assert _args("--routing_pool_mode", "hard_top1").routing_pool_mode == "hard_top1"
    with pytest.raises(SystemExit):
        _args("--routing_pool_mode", "argmax")


def test_default_mode_is_bit_identical_and_adds_no_key():
    base, soft = _build(_margs()), _build(_margs(routing_pool_mode="soft"))
    for wt in (True, False):
        a, b = _forward(base, _inputs(), with_text=wt), _forward(soft, _inputs(), with_text=wt)
        assert _assert_same_tree(a, b) > 20
        assert not any(k.startswith("routing_pool_") for k in b)
    sa, sb = base.state_dict(), soft.state_dict()
    assert set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_hand_fixture_row_mass_tie_zero_row_empty_slot_and_statistics(hard_model):
    P = _crafted()
    out = _with_plan(hard_model, P, with_text=False)
    assert torch.equal(out["local_routing_matrix"], P)                              # the plan itself is not rewritten
    v = out["visual_tokens"].detach()
    z, empty, share, moved = _reference(P, v)
    got = out["local_semantic_visual_tokens"].detach()
    assert torch.allclose(got, z, atol=1e-6)
    # image 0 by hand: slot 0 = row 1 alone (the tie goes to the first index), slot 1 = row 0 alone, the zero row gives nothing
    assert torch.allclose(got[0, 0], v[0, 1], atol=1e-6) and torch.allclose(got[0, 1], v[0, 0], atol=1e-6)
    # image 3, slot 2 = row 2 alone although its row mass (2.0) is the largest: row mass weights, not counts
    assert torch.allclose(got[3, 2], v[3, 2], atol=1e-6)
    # image 1: all three rows go to slot 3 with row masses .7, .5, 1.0
    w = torch.tensor([.7, .5, 1.0])
    assert torch.allclose(got[1, 3], (w[:, None] * v[1]).sum(0) / w.sum(), atol=1e-6)
    # empty slots keep the soft token (image 0 slot 2: plan column [.3, .1, 0])
    assert bool(empty[0, 2]) and torch.allclose(got[0, 2], (.3 * v[0, 0] + .1 * v[0, 1]) / .4, atol=1e-6)
    assert torch.equal(out["routing_pool_empty_frac"], empty.float().mean(-1))
    for m in range(L):
        assert torch.equal(out[f"routing_pool_empty_frac_s{m + 1}"], empty[:, m].float())
        assert torch.allclose(out[f"routing_pool_slot_share_s{m + 1}"], share[:, m], atol=1e-6)
    assert torch.allclose(out["routing_pool_moved_mass"], moved, atol=1e-6)
    # the zero row of image 0 is not counted for slot 0: shares over the two non-zero rows
    assert float(out["routing_pool_slot_share_s1"][0]) == pytest.approx(0.5) and float(out["routing_pool_slot_share_s2"][0]) == pytest.approx(0.5)
    # all-zero image: nothing is won, every slot is empty, statistics finite
    assert float(out["routing_pool_empty_frac"][2]) == 1.0 and all(float(out[f"routing_pool_slot_share_s{m}"][2]) == 0.0 for m in (1, 2, 3, 4))
    assert all(torch.isfinite(out[k]).all() for k in out if k.startswith("routing_pool_"))


def test_straight_through_surrogate_gradient_and_fallback_gradient(hard_model):
    P = _crafted().requires_grad_(True)
    out = _with_plan(hard_model, P, with_text=False)
    z = out["local_semantic_visual_tokens"]; v = out["visual_tokens"].detach()
    g = torch.randn(z.shape, generator=torch.Generator().manual_seed(3))
    (z * g).sum().backward()
    assert P.grad is not None and bool(torch.isfinite(P.grad).all())
    zr, empty, _, _ = _reference(P.detach(), v)
    Pd = P.detach(); r = Pd.sum(-1)
    exp = torch.zeros_like(Pd)
    for b in range(_B):
        for m in range(L):
            if bool(empty[b, m]):                       # fallback slot: the gradient of the soft token
                den = float(Pd[b, :, m].sum())
                if den > 0:
                    exp[b, :, m] = ((v[b] - zr[b, m]) @ g[b, m]) / den
                else:                                   # zero-mass plan column: soft mode's clamped denominator (token 0, d/dP = v / 1e-6)
                    exp[b, :, m] = (v[b] @ g[b, m]) / 1e-6
            else:                                       # hard slot: dW/dP = I at the hard weights, S = the hard column mass
                top = Pd[b].argmax(-1)
                S = float(sum(r[b, n] for n in range(_N) if int(top[n]) == m and float(r[b, n]) > 0))
                exp[b, :, m] = ((v[b] - zr[b, m]) @ g[b, m]) / S
    assert torch.allclose(P.grad, exp, atol=1e-5, rtol=1e-4)
    # a NON-selected entry of a hard slot receives a non-zero gradient (surrogate, not the exact gradient of the argmax)
    assert float(P.grad[1, 0, 3].abs()) > 0 and float(P.grad[3, 1, 0].abs()) > 0
    # the all-zero image: finite, and the forward value does not depend on the surrogate term
    assert bool(torch.isfinite(P.grad[2]).all())


def test_all_zero_plan_is_finite_forward_and_backward(hard_model):
    P = torch.zeros(_B, _N, L, requires_grad=True)
    out = _with_plan(hard_model, P, with_text=False)
    z = out["local_semantic_visual_tokens"]
    assert bool(torch.isfinite(z).all()) and float(out["routing_pool_empty_frac"].min()) == 1.0
    assert bool(torch.isfinite(out["routing_pool_moved_mass"]).all())
    z.sum().backward()
    assert bool(torch.isfinite(P.grad).all())


def test_plan_ot_and_distillation_inputs_equal_soft_mode_on_the_same_state():
    soft, hard = _build(_margs()), _build(_margs(routing_pool_mode="hard_top1"))
    ss, sh = soft.state_dict(), hard.state_dict()
    assert set(ss) == set(sh) and all(torch.equal(ss[k], sh[k]) for k in ss)       # no new parameter or buffer
    a, b = _forward(soft, _inputs(), with_text=True), _forward(hard, _inputs(), with_text=True)
    keys = ("local_routing_matrix", "routing_matrix", "routing_matrix_premask", "free_plan_premask", "free_plan_agree", "ot_cost",
            "free_anchor_tokens", "visual_tokens", "global_visual_token")
    n = 0
    for k in keys:
        if a.get(k) is not None:
            assert torch.equal(a[k], b[k]), k; n += 1
    assert n >= 6
    assert not torch.equal(a["local_semantic_visual_tokens"], b["local_semantic_visual_tokens"])       # only the pooled tokens move
    assert torch.equal(a["semantic_visual_tokens"][:, 0], b["semantic_visual_tokens"][:, 0])           # the global slot does not pool
    # with the real plan, the hard tokens equal the reference on that plan
    z, _, _, _ = _reference(b["local_routing_matrix"].detach(), b["visual_tokens"].detach())
    assert torch.allclose(b["local_semantic_visual_tokens"].detach(), z, atol=1e-5)


def test_same_pooling_operation_in_train_and_eval_for_the_same_plan(hard_model):
    P = _crafted()
    tr = _with_plan(hard_model, P, with_text=False)
    hard_model.eval()
    try:
        with torch.no_grad():
            ev = _with_plan(hard_model, P, with_text=False)
    finally:
        hard_model.train()
    assert torch.equal(tr["visual_tokens"], ev["visual_tokens"])
    assert torch.equal(tr["local_semantic_visual_tokens"].detach(), ev["local_semantic_visual_tokens"])
    for k in tr:
        if k.startswith("routing_pool_"):
            assert torch.equal(tr[k], ev[k]), k


def test_log_keys_only_in_hard_mode():
    base = _build_active_loss_types(_args())
    on = _build_active_loss_types(_args("--routing_pool_mode", "hard_top1"))
    add = [k for k in on if k not in base]
    assert sorted(add) == sorted(["routing_pool_empty_frac", "routing_pool_moved_mass"] + [f"routing_pool_empty_frac_s{m}" for m in (1, 2, 3, 4)]
                                 + [f"routing_pool_slot_share_s{m}" for m in (1, 2, 3, 4)])
    assert [k for k in base if k not in on] == []


def test_validator_passes_on_defaults_and_on_the_arm():
    _validate_r7_args(_args())
    _validate_r7_args(_args("--routing_pool_mode", "hard_top1"))


@pytest.mark.parametrize("argv, needle", [
    (("--routing_hard",), "--routing_hard"),
    (("--routing_plan_detach_pool",), "--routing_plan_detach_pool"),
    (("--routing_dustbin_kappa", "1.0"), "--routing_dustbin_kappa"),
    (("--slot_sequential_residual",), "--slot_sequential_residual"),
    (("--use_per_cb_attn_pool",), "--use_per_cb_attn_pool"),
    (("--route_global_text",), "--route_global_text"),
    (("--router_type", "attention"), "Sinkhorn router"),
])
def test_validator_refuses_hard_pooling_with(argv, needle):
    with pytest.raises(ValueError) as e:
        _validate_r7_args(_args("--routing_pool_mode", "hard_top1", *argv))
    assert needle in str(e.value)


def test_model_constructor_refuses_an_unknown_mode():
    with pytest.raises(ValueError):
        _build(_margs(routing_pool_mode="argmax"))
