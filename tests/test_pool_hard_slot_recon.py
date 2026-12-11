"""(2026-11-24, stage V8 R8 arm HPSD = HPL + SDC; stageV8/PREREGISTRATION_R8_HPSD.md)
No source change: --routing_pool_mode hard_top1 together with --lambda_slot_recon (and the SDC flag pair). This file checks the
COMBINATION on the unchanged source:
  - the reconstruction weights q are the weights the slots were really pooled with: the hard weights H for a slot that won at least
    one patch (each such patch is the target of exactly one hard slot), the soft plan column for a fallback slot;
  - the model's terms equal slot_recon_terms on those weights and differ from the same call on the soft plan;
  - the plan, the OT cost and the distillation inputs equal the SDC-only model on the same state, and the hard tokens equal the
    HPL-only model's tokens on the same state (the decoder changes no forward value outside its own terms);
  - validator, log keys and the loss total (global NT-Xent / 5 + lambda x mean of the two views).
Run with GDNA_NUM_SEMANTIC_PARTS=5."""
from __future__ import annotations

from unittest import mock

import pytest
import torch

from config import Config
from loss_siglip2 import DNACodonHashLoss
from model_siglip2 import slot_recon_terms
from train_siglip2 import _build_active_loss_types, _validate_r7_args

from tests.test_train_routing_mode import _B, _N, _build, _forward, _inputs, _model_args  # noqa: E402

L = 4; LAM = 1.2
LB = ("--hash_target_mode", "siglip_cos", "--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token", "--use_paired_aug_ntxent")
ARM = ("--routing_pool_mode", "hard_top1", "--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all", "--lambda_slot_recon", str(LAM))


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    b = dict(adapter_dropout=0.0, codebook_update="ema", axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6,
             routing_adaptive_topp_max=0.95, free_router="anchors", sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0)
    b.update(kw)
    return _model_args(**b)


def _both(**kw):
    return _margs(routing_pool_mode="hard_top1", lambda_slot_recon=LAM, slot_recon_positions=_N, cibhash_local_target="none", **kw)


def _crafted():
    """[4, 3, 4] post-mask plans. image 0: slots 1 and 0 win one row each (row 2 has zero mass), slots 2, 3 fall back (slot 2 has soft
    mass, slot 3 only .1); image 1: slot 3 wins all rows; image 2: all zero; image 3: slots 0, 1, 2 win one row each."""
    P = torch.zeros(_B, _N, L)
    P[0, 0] = torch.tensor([.2, .5, .3, .0]); P[0, 1] = torch.tensor([.4, .4, .1, .1])
    P[1, 0] = torch.tensor([.1, .0, .0, .6]); P[1, 1] = torch.tensor([.0, .2, .0, .3]); P[1, 2] = torch.tensor([.0, .0, .1, .9])
    P[3, 0] = torch.tensor([.9, .1, .0, .0]); P[3, 1] = torch.tensor([.0, .3, .1, .0]); P[3, 2] = torch.tensor([.1, .1, 1.8, .0])
    return P


def _with_plan(model, P, *, with_text=False, seed=7):
    orig = model.router.forward; calls = []

    def fake(**kw):
        r = orig(**kw)
        if not calls:
            r = dict(r); r["routing_matrix"] = P
        calls.append(1)
        return r

    with mock.patch.object(model.router, "forward", side_effect=fake):
        return _forward(model, _inputs(), with_text=with_text, seed=seed)


def _expected_weights(P):
    """hard weights where the slot won a patch, the soft column where it fell back (independent loops)."""
    W = torch.zeros_like(P)
    for b in range(P.shape[0]):
        won = {m: [] for m in range(L)}
        for n in range(P.shape[1]):
            r = float(P[b, n].sum())
            if r > 0:
                m = max(range(L), key=lambda j: (float(P[b, n, j]), -j)); won[m].append((n, r))
        for m in range(L):
            if won[m]:
                for n, r in won[m]:
                    W[b, n, m] = r
            else:
                W[b, :, m] = P[b, :, m]
    return W


@pytest.fixture(scope="module")
def model():
    return _build(_both())


def test_reconstruction_weights_are_the_real_pooling_weights(model):
    P = _crafted(); inp = _inputs()
    out = _with_plan(model, P)
    W = _expected_weights(P)
    s = out["semantic_visual_tokens"][:, 1:]
    ref = slot_recon_terms(model.slot_decoder, s, inp["cached_visual_tokens_raw"], W)
    soft = slot_recon_terms(model.slot_decoder, s, inp["cached_visual_tokens_raw"], P)
    for k, r in (("slot_recon_loss", "rec"), ("slot_recon_l0", "l0"), ("slot_recon_shuffled", "shuf"), ("slot_recon_active", "active")):
        assert torch.allclose(out[k], ref[r], atol=1e-6), k
    assert abs(float(out["slot_recon_loss"]) - float(soft["rec"])) > 1e-4 and abs(float(out["slot_recon_l0"]) - float(soft["l0"])) > 1e-4
    # hard slots: every non-zero row is the target of exactly one hard slot (exclusive); fallback slots re-read rows (soft)
    hard = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    assert torch.equal((1.0 - out["routing_pool_empty_frac_s1"]).bool(), hard[:, 0])
    Wh = W * hard[:, None, :].float()
    assert int((Wh > 0).sum(-1).max()) == 1 and torch.equal((Wh > 0).sum(-1)[P.sum(-1) > 0], torch.ones(8, dtype=torch.long))
    # active = slots with positive pooled mass: image 0 has 4 (2 hard + 2 fallback with soft mass), image 1 has 3 (slot 3 hard, slots 0-2
    # fall back with soft mass), image 2 none, image 3 has 3 (slot 3 falls back on a zero column)
    assert float(out["slot_recon_active"]) == pytest.approx((4 + 4 + 0 + 3) / 16)


def test_hard_tokens_equal_hpl_only_and_plan_side_equals_sdc_only_on_the_same_state():
    both, hpl, sdc = _build(_both()), _build(_margs(routing_pool_mode="hard_top1", cibhash_local_target="none")), \
        _build(_margs(lambda_slot_recon=LAM, slot_recon_positions=_N, cibhash_local_target="none"))
    sb, sh = both.state_dict(), hpl.state_dict()
    assert all(torch.equal(sb[k], sh[k]) for k in sh) and all(k.startswith("slot_decoder.") for k in set(sb) - set(sh))
    a, h, s = (_forward(m, _inputs(), with_text=True) for m in (both, hpl, sdc))
    for k in ("local_semantic_visual_tokens", "semantic_visual_tokens", "quantized_tokens", "codebook_indices", "base_indices", "local_routing_matrix",
              "routing_pool_empty_frac", "routing_pool_moved_mass"):
        assert torch.equal(a[k], h[k]), k                       # the decoder changes no forward value of the hard-pooling model
    for k in ("local_routing_matrix", "routing_matrix", "routing_matrix_premask", "free_plan_premask", "ot_cost", "visual_tokens"):
        if a.get(k) is not None:
            assert torch.equal(a[k], s[k]), k                   # the plan side is the SDC-only model's
    assert not torch.equal(a["local_semantic_visual_tokens"], s["local_semantic_visual_tokens"])
    assert not torch.equal(a["slot_recon_loss"], s["slot_recon_loss"])
    # gradient of the term reaches the plan through the pooled tokens (straight-through), the visual adapter and the decoder
    both.zero_grad(set_to_none=True)
    P = _crafted().requires_grad_(True)
    o = _with_plan(both, P)
    o["slot_recon_loss"].backward()
    assert P.grad is not None and bool(torch.isfinite(P.grad).all()) and float(P.grad.abs().sum()) > 0
    got = {n for n, p in both.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert any(n.startswith("visual_adapter.") for n in got) and any(n.startswith("slot_decoder.") for n in got)
    assert not any(n.startswith("quantizer.") for n in got)


def test_validator_log_keys_and_loss_total_for_the_arm():
    cache = ("--siglip2_feature_cache_dir", "/nonexistent/cache")
    _validate_r7_args(_args(*LB, *ARM, *cache))
    with pytest.raises(ValueError):
        _validate_r7_args(_args(*LB, *ARM, *cache, "--routing_plan_detach_pool"))
    base = _build_active_loss_types(_args(*LB)); on = _build_active_loss_types(_args(*LB, *ARM))
    add = [k for k in on if k not in base]
    assert {"loss_slot_recon", "slot_recon_l0", "slot_recon_shuffled", "slot_recon_active", "routing_pool_empty_frac", "routing_pool_moved_mass"} <= set(add)
    assert len(add) == 4 + 10
    m = _build(_both())
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    o1, o2 = _forward(m, i1, with_text=True), _forward(m, i2, with_text=True)
    c_on, c_off = DNACodonHashLoss(_args(*LB, *ARM)), DNACodonHashLoss(_args(*LB, *ARM[:6]))
    a, b = c_on(outputs=o1, outputs_view2=o2, epoch=0), c_off(outputs=o1, outputs_view2=o2, epoch=0)
    want = 0.5 * (o1["slot_recon_loss"] + o2["slot_recon_loss"])
    assert torch.allclose(a["loss_slot_recon"], want) and torch.allclose(a["loss"] - b["loss"], LAM * want, atol=1e-5)
    sv1, sv2 = o1["semantic_visual_tokens"], o2["semantic_visual_tokens"]
    g = c_on._loss_cibhash_visual_per_codebook(sv1[:, :1], sv2[:, :1], temperature=c_on.cibhash_temperature)[0]
    assert torch.allclose(a["loss_cibhash_ntxent"], g / sv1.shape[1])
