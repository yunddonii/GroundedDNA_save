"""(2026-11-23, stage V8 R7 arm SDC; stageV8/DESIGN_R7_HARDPOOL_SLOTDEC.md + Amendment 1)
--lambda_slot_recon: a training-only shared MLP decoder reconstructs, for each local slot, the frozen patch tokens of the
patches that slot pooled. Per forward (fp32):
  u = y / max(||y||, 1e-6); mu_d, sigma_d = population mean / RMS deviation of feature d over the B x N patches of this forward;
  t = (u - mu) / max(sigma, 1e-6) (no gradient); q[n, m] = pooling weight normalised over n (no gradient);
  rec = mean over active (b, m) of sum_n q ||dec(s)_n - t_n||^2 / D;  l0 = the same reduction for a zero output;
  shuf = rec with only the slot tokens taken from the next image (no gradient; None when B < 2).
Checks (audit_R7_design items 2, 3, 5): the unequal-q zero-output baseline counterexample; a hand example against loops;
target and q carry no gradient; shuffle; constant target / empty slots / B = 1; weight 0 -> no module and identical state,
outputs and loss; the other modules' initial values do not depend on the decoder; gradient to the visual adapter and the
decoder, none to the EMA codebooks; paired-view mean and the single-view validation forward; global / 5 kept; validator; log
keys; the decoder parameters are in the trainer's optimiser group.
Run with GDNA_NUM_SEMANTIC_PARTS=5."""
from __future__ import annotations

import pytest
import torch

from config import Config
from loss_siglip2 import DNACodonHashLoss
from model_siglip2 import SlotPatchDecoder, slot_recon_terms
from train_siglip2 import _build_active_loss_types, _validate_r7_args

from tests.test_train_routing_mode import _B, _N, _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

LB = ("--hash_target_mode", "siglip_cos", "--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token", "--use_paired_aug_ntxent")
OFF = ("--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all")
LAM = 1.2


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    b = dict(adapter_dropout=0.0, codebook_update="ema", axis_center="none", routing_adaptive_topp=True, routing_adaptive_topp_min=0.6,
             routing_adaptive_topp_max=0.95, free_router="anchors", sinkhorn_lambda_a=1.0, sinkhorn_lambda_b=1.0)
    b.update(kw)
    return _model_args(**b)


class _Const(torch.nn.Module):
    """decoder stub: the same output for every slot / position (optionally a given [B, N, D] tensor)."""
    def __init__(self, value):
        super().__init__(); self.value = value

    def forward(self, s):
        B, Ls = s.shape[:2]
        v = self.value
        return v.unsqueeze(1).expand(B, Ls, *v.shape[1:]) + 0.0 * s.sum()


def _target(y):
    u = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    mu = u.mean(dim=(0, 1), keepdim=True); sd = (u - mu).pow(2).mean(dim=(0, 1), keepdim=True).sqrt().clamp_min(1e-6)
    return (u - mu) / sd


# ------------------------------------------------------------------ the zero-output baseline (supervision's counterexample)
def test_zero_output_baseline_follows_q_and_is_not_one_in_general():
    y = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]])                               # B 1, N 3, D 2 (unit vectors)
    t = _target(y)
    assert torch.allclose(t.pow(2).mean(-1), torch.tensor([[.5, .5, 2.]]), atol=1e-6)   # per-patch squared error / D of a zero output
    s = torch.zeros(1, 1, 2); dec = _Const(torch.zeros(1, 3, 2))
    for q, want in (((1., 1., 1.), 1.0), ((0., 0., 1.), 2.0), ((1., 0., 0.), 0.5), ((1., 0., 3.), (0.5 + 3 * 2.0) / 4)):
        r = slot_recon_terms(dec, s, y, torch.tensor(q).view(1, 3, 1))
        assert float(r["l0"]) == pytest.approx(want, abs=1e-6)
        assert float(r["rec"]) == pytest.approx(want, abs=1e-6)                      # a zero output scores exactly l0
        assert r["shuf"] is None and float(r["active"]) == 1.0                       # B = 1: the shuffle reading is NA
    perfect = slot_recon_terms(_Const(t), s, y, torch.tensor((0., 0., 1.)).view(1, 3, 1))
    assert float(perfect["rec"]) == pytest.approx(0.0, abs=1e-10) and float(perfect["l0"]) == pytest.approx(2.0, abs=1e-6)


# ------------------------------------------------------------------ hand example against loops
def _loops(dec, s, y, w):
    B, Ls, _ = s.shape; N, D = y.shape[1], y.shape[2]
    t = _target(y); pred = dec(s)
    rec = l0 = 0.0; act = 0
    for b in range(B):
        for m in range(Ls):
            mass = float(w[b, :, m].sum())
            if mass <= 0:
                continue
            act += 1
            for n in range(N):
                q = float(w[b, n, m]) / mass
                rec += q * float((pred[b, m, n] - t[b, n]).pow(2).sum()) / D
                l0 += q * float(t[b, n].pow(2).sum()) / D
    return rec / max(act, 1), l0 / max(act, 1), act / (B * Ls)


def test_terms_match_independent_loops_with_unequal_weights_and_an_empty_slot():
    g = torch.Generator().manual_seed(0)
    B, Ls, N, D, Dt = 3, 4, 5, 6, 7
    torch.manual_seed(11); dec = SlotPatchDecoder(d_slot=D, d_out=Dt, n_pos=N, n_slots=Ls, hidden=16)
    with torch.no_grad():
        dec.slot_emb.normal_(generator=g)
    s = torch.randn(B, Ls, D, generator=g); y = torch.randn(B, N, Dt, generator=g) * torch.tensor([1., 5., 20., 1., 1.]).view(1, N, 1)
    w = torch.rand(B, N, Ls, generator=g); w[1, :, 2] = 0.0; w[0, 3, :] = 0.0       # one empty slot, one zero row
    r = slot_recon_terms(dec, s, y, w)
    rec, l0, active = _loops(dec, s, y, w)
    assert float(r["rec"]) == pytest.approx(rec, rel=1e-5) and float(r["l0"]) == pytest.approx(l0, rel=1e-5)
    assert float(r["active"]) == pytest.approx(active) and active == 11 / 12
    # shuffle: ONLY the slot tokens come from the next image; q, target and embeddings stay with the receiving image
    rs, _, _ = _loops(dec, s.roll(-1, 0), y, w)
    assert float(r["shuf"]) == pytest.approx(rs, rel=1e-5) and abs(rs - rec) > 1e-4
    assert not r["shuf"].requires_grad and not r["l0"].requires_grad and r["rec"].requires_grad
    # scale of y does not matter (unit direction), a different batch composition does (batch standardisation)
    r2 = slot_recon_terms(dec, s, y * 3.0, w)
    assert float(r2["rec"]) == pytest.approx(float(r["rec"]), rel=1e-5)
    r3 = slot_recon_terms(dec, s[:2], y[:2], w[:2])
    assert abs(float(r3["l0"]) - float(r["l0"])) > 1e-6


def test_target_and_weights_carry_no_gradient_and_slots_and_decoder_do():
    g = torch.Generator().manual_seed(1)
    torch.manual_seed(12); dec = SlotPatchDecoder(d_slot=6, d_out=7, n_pos=5, n_slots=4, hidden=16)
    s = torch.randn(2, 4, 6, generator=g, requires_grad=True)
    y = torch.randn(2, 5, 7, generator=g, requires_grad=True); w = torch.rand(2, 5, 4, generator=g, requires_grad=True)
    r = slot_recon_terms(dec, s, y, w)
    r["rec"].backward()
    assert y.grad is None and w.grad is None
    assert s.grad is not None and float(s.grad.abs().sum()) > 0
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in dec.named_parameters())


def test_constant_target_no_active_slot_and_single_image_are_finite():
    torch.manual_seed(13); dec = SlotPatchDecoder(d_slot=6, d_out=7, n_pos=5, n_slots=4, hidden=16)
    g = torch.Generator().manual_seed(2)
    s = torch.randn(2, 4, 6, generator=g, requires_grad=True)
    const = slot_recon_terms(dec, s, torch.ones(2, 5, 7), torch.rand(2, 5, 4, generator=g))
    assert float(const["l0"]) == 0.0 and bool(torch.isfinite(const["rec"])) and bool(torch.isfinite(const["shuf"]))   # t = 0 exactly
    zero = slot_recon_terms(dec, s, torch.zeros(2, 5, 7), torch.rand(2, 5, 4, generator=g))
    assert bool(torch.isfinite(zero["rec"])) and float(zero["l0"]) == 0.0
    none = slot_recon_terms(dec, s, torch.randn(2, 5, 7, generator=g), torch.zeros(2, 5, 4))
    assert float(none["rec"]) == 0.0 and float(none["l0"]) == 0.0 and float(none["active"]) == 0.0
    none["rec"].backward()
    assert bool(torch.isfinite(s.grad).all())
    one = slot_recon_terms(dec, s[:1], torch.randn(1, 5, 7, generator=g), torch.rand(1, 5, 4, generator=g))
    assert one["shuf"] is None and bool(torch.isfinite(one["rec"]))


def test_decoder_shape_and_broadcast_rule():
    torch.manual_seed(14); dec = SlotPatchDecoder(d_slot=6, d_out=7, n_pos=5, n_slots=4, hidden=16)
    s = torch.randn(2, 4, 6)
    out = dec(s)
    assert out.shape == (2, 4, 5, 7)
    assert torch.allclose(out[1, 2, 3], dec.mlp(s[1, 2] + dec.slot_emb[2] + dec.pos_emb[3]), atol=1e-6)   # x = s + e_m + p_n
    assert len([m for m in dec.mlp if isinstance(m, torch.nn.Linear)]) == 4
    with pytest.raises(ValueError):
        dec(torch.randn(2, 3, 6))


# ------------------------------------------------------------------ model
@pytest.fixture(scope="module")
def models():
    base = _build(_margs())
    off = _build(_margs(lambda_slot_recon=0.0))
    on = _build(_margs(lambda_slot_recon=LAM, slot_recon_positions=_N))
    return base, off, on


def test_weight_zero_builds_no_module_and_is_bit_identical():
    base, off = _build(_margs()), _build(_margs(lambda_slot_recon=0.0))
    assert off.slot_decoder is None
    sa, sb = base.state_dict(), off.state_dict()
    assert set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    for wt in (True, False):
        a, b = _forward(base, _inputs(), with_text=wt), _forward(off, _inputs(), with_text=wt)
        assert _assert_same_tree(a, b) > 20 and not any(k.startswith("slot_recon") for k in b)


def test_decoder_does_not_change_any_other_initial_value_or_output():
    base = _build(_margs()); rng_base = torch.random.get_rng_state()                 # fresh: no EMA write yet
    on = _build(_margs(lambda_slot_recon=LAM, slot_recon_positions=_N)); rng_on = torch.random.get_rng_state()
    # building the decoder leaves the global RNG stream where it is without the decoder (shuffling / dropout after the build are not shifted)
    assert torch.equal(rng_base, rng_on)
    sa, sb = base.state_dict(), on.state_dict()
    extra = set(sb) - set(sa)
    assert set(sa) <= set(sb) and extra and all(k.startswith("slot_decoder.") for k in extra)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)                                # the global RNG state is restored after construction
    a, b = _forward(base, _inputs(), with_text=True), _forward(on, _inputs(), with_text=True)
    new = set(b) - set(a)
    assert new == {"slot_recon_loss", "slot_recon_l0", "slot_recon_shuffled", "slot_recon_active"}
    assert _assert_same_tree(a, {k: b[k] for k in a}) > 20                           # codes, tokens, plans: unchanged by the decoder


def test_model_terms_equal_the_function_on_the_forward_s_own_tensors(models):
    _, _, on = models
    inp = _inputs()
    out = _forward(on, inp, with_text=True)
    ref = slot_recon_terms(on.slot_decoder, out["semantic_visual_tokens"][:, 1:], inp["cached_visual_tokens_raw"], out["local_routing_matrix"])
    for k, r in (("slot_recon_loss", "rec"), ("slot_recon_l0", "l0"), ("slot_recon_shuffled", "shuf"), ("slot_recon_active", "active")):
        assert torch.allclose(out[k], ref[r], atol=1e-6), k
    assert float(out["slot_recon_l0"]) > 0 and float(out["slot_recon_active"]) == 1.0


def test_gradient_reaches_adapter_and_decoder_not_the_ema_codebooks(models):
    _, _, on = models
    on.zero_grad(set_to_none=True)
    out = _forward(on, _inputs(), with_text=True)
    out["slot_recon_loss"].backward()
    got = {n for n, p in on.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert any(n.startswith("visual_adapter.") for n in got)
    assert {n for n, _ in on.named_parameters() if n.startswith("slot_decoder.")} <= got
    assert not any(n.startswith("quantizer.") or n.startswith("codon_heads.") or n.startswith("backbone.") for n in got)
    assert not any(n.startswith("quantizer.") for n, p in on.named_parameters() if p.requires_grad and "codebook" in n)   # EMA bank: a buffer
    on.zero_grad(set_to_none=True)


def test_single_view_eval_forward_carries_the_terms(models):
    """the trainer's validation pass: model.eval(), one canonical forward, no caption routing."""
    _, _, on = models
    on.eval()
    try:
        with torch.no_grad():
            out = _forward(on, _inputs(), with_text=False)
    finally:
        on.train()
    assert all(out.get(k) is not None for k in ("slot_recon_loss", "slot_recon_l0", "slot_recon_shuffled", "slot_recon_active"))
    assert bool(torch.isfinite(out["slot_recon_loss"])) and not out["slot_recon_loss"].requires_grad


def test_decoder_parameters_fall_in_the_trainer_s_optimiser_group(models):
    _, _, on = models
    other = [n for n, p in on.named_parameters() if p.requires_grad and not n.startswith("backbone.")]     # train_siglip2.py 'other_params'
    dec = [n for n, _ in on.named_parameters() if n.startswith("slot_decoder.")]
    assert len(dec) == 10 and set(dec) <= set(other)                                 # slot_emb, pos_emb, 4 x (weight, bias)


# ------------------------------------------------------------------ loss
def _three(**kw):
    m = _build(_margs(**kw))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    return m, (_forward(m, i1, with_text=True), _forward(m, i2, with_text=True))


def test_paired_mean_single_view_and_the_total():
    _, (o1, o2) = _three(lambda_slot_recon=LAM, slot_recon_positions=_N, cibhash_local_target="none")
    c_on = DNACodonHashLoss(_args(*LB, *OFF, "--lambda_slot_recon", str(LAM)))
    c_off = DNACodonHashLoss(_args(*LB, *OFF))
    assert c_on.lambda_slot_recon == LAM and c_off.lambda_slot_recon == 0.0
    a, b = c_on(outputs=o1, outputs_view2=o2, epoch=0), c_off(outputs=o1, outputs_view2=o2, epoch=0)
    want = 0.5 * (o1["slot_recon_loss"] + o2["slot_recon_loss"])
    assert torch.allclose(a["loss_slot_recon"], want) and float(want) > 0
    assert torch.allclose(a["slot_recon_l0"], 0.5 * (o1["slot_recon_l0"] + o2["slot_recon_l0"]))
    assert torch.allclose(a["slot_recon_shuffled"], 0.5 * (o1["slot_recon_shuffled"] + o2["slot_recon_shuffled"]))
    assert float(a["slot_recon_active"]) == 1.0
    assert torch.allclose(a["loss"] - b["loss"], LAM * want, atol=1e-5)              # the only difference of the total
    assert "loss_slot_recon" not in b
    for k in b:
        if k != "loss" and torch.is_tensor(b[k]):
            assert torch.equal(a[k], b[k]), k                                        # every other component unchanged
    # the global slot keeps its 1 / M share (RLO rule)
    sv1, sv2 = o1["semantic_visual_tokens"], o2["semantic_visual_tokens"]
    g = c_on._loss_cibhash_visual_per_codebook(sv1[:, :1], sv2[:, :1], temperature=c_on.cibhash_temperature)[0]
    assert torch.allclose(a["loss_cibhash_ntxent"], g / sv1.shape[1])
    # single view (the validation pass): the term is that forward's own value
    s = c_on(outputs=o1, epoch=0)
    assert torch.equal(s["loss_slot_recon"], o1["slot_recon_loss"]) and torch.equal(s["slot_recon_l0"], o1["slot_recon_l0"])
    # NA shuffle (B < 2) stays None; a forward without the term is refused
    o1n = dict(o1, slot_recon_shuffled=None)
    assert c_on(outputs=o1n, outputs_view2=o2, epoch=0)["slot_recon_shuffled"] is None
    with pytest.raises(RuntimeError):
        c_on(outputs={k: v for k, v in o1.items() if k != "slot_recon_loss"}, outputs_view2=o2, epoch=0)


def test_negative_weight_is_refused_by_the_loss_and_the_validator():
    with pytest.raises(ValueError):
        DNACodonHashLoss(_args(*LB, "--lambda_slot_recon", "-1"))
    with pytest.raises(ValueError):
        _validate_r7_args(_args(*LB, "--lambda_slot_recon", "-1"))


def test_log_keys_only_when_on():
    base = _build_active_loss_types(_args(*LB))
    on = _build_active_loss_types(_args(*LB, "--lambda_slot_recon", "1.2"))
    assert [k for k in on if k not in base] == ["loss_slot_recon", "slot_recon_l0", "slot_recon_shuffled", "slot_recon_active"]
    assert [k for k in base if k not in on] == []


def test_validator_passes_on_the_arm_and_refuses_conflicts():
    cache = ("--siglip2_feature_cache_dir", "/nonexistent/cache")
    _validate_r7_args(_args(*LB, *OFF, *cache, "--lambda_slot_recon", "1.2"))
    for argv, needle in (((), "cached patch tokens"),
                         ((*cache, "--route_global_text"), "--route_global_text"),
                         ((*cache, "--slot_sequential_residual"), "--slot_sequential_residual"),
                         ((*cache, "--use_per_cb_attn_pool"), "--use_per_cb_attn_pool"),
                         ((*cache, "--use_decoder"), "--use_decoder"),
                         ((*cache, "--router_type", "attention"), "Sinkhorn router")):
        with pytest.raises(ValueError) as e:
            _validate_r7_args(_args(*LB, *OFF, "--lambda_slot_recon", "1.2", *argv))
        assert needle in str(e.value), (argv, str(e.value))
    with pytest.raises(ValueError) as e:                                             # needs the paired views and the visual-token source
        _validate_r7_args(_args(*cache, "--lambda_slot_recon", "1.2"))
    assert "--use_paired_aug_ntxent" in str(e.value) and "--cibhash_ntxent_source visual_token" in str(e.value)


# ------------------------------------------------------------------ epoch means of the log (audit_R7_implementation item 2)
def test_r7_diagnostics_are_averaged_over_processed_rows_and_old_columns_keep_n():
    """N = 5 rows, batch 2, drop_last: 4 rows are processed. Existing columns keep sum / N (the stored logs' convention); the R7
    diagnostic columns are divided by the rows they were observed on; a column never observed is NaN, not 0."""
    import math
    from train_siglip2 import _epoch_accumulate, _epoch_means, _is_r7_diag
    keys = ["loss", "loss_cibhash_ntxent", "routing_mean_effective_k", "loss_slot_recon", "slot_recon_l0", "slot_recon_active", "slot_recon_shuffled",
            "routing_pool_empty_frac"] + [f"routing_pool_slot_share_s{m}" for m in (1, 2, 3, 4)]
    assert [k for k in keys if _is_r7_diag(k)] == keys[3:] and not any(_is_r7_diag(k) for k in keys[:3])
    sums = {k: 0.0 for k in keys}; counts = {}
    share = (0.4, 0.3, 0.2, 0.1)
    for b in range(2):                                    # two full batches of 2; the fifth row is dropped by the loader
        vals = {"loss": 2.0, "loss_cibhash_ntxent": torch.tensor(1.0), "routing_mean_effective_k": torch.tensor([2.0, 4.0]),
                "loss_slot_recon": torch.tensor(0.9), "slot_recon_l0": torch.tensor(1.0), "slot_recon_active": torch.tensor(1.0),
                "slot_recon_shuffled": torch.tensor(1.1) if b == 0 else None,             # not observed in the second batch
                "routing_pool_empty_frac": torch.tensor([0.0, 0.5])}
        vals.update({f"routing_pool_slot_share_s{m + 1}": torch.tensor([share[m], share[m]]) for m in range(4)})
        for k in keys:
            _epoch_accumulate(sums, counts, k, vals[k], 2)
    out = _epoch_means(sums, counts, 5, keys)
    assert out["loss"] == pytest.approx(2.0 * 4 / 5) and out["loss_cibhash_ntxent"] == pytest.approx(4 / 5)       # old convention: / N
    assert out["routing_mean_effective_k"] == pytest.approx(3.0 * 4 / 5)                                          # an old routing_ column too
    assert out["slot_recon_active"] == pytest.approx(1.0) and out["loss_slot_recon"] == pytest.approx(0.9) and out["slot_recon_l0"] == pytest.approx(1.0)
    assert sum(out[f"routing_pool_slot_share_s{m}"] for m in (1, 2, 3, 4)) == pytest.approx(1.0)
    assert out["routing_pool_empty_frac"] == pytest.approx(0.25)
    assert out["slot_recon_shuffled"] == pytest.approx(1.1) and counts["slot_recon_shuffled"] == 2               # its own count, not 4
    assert "loss" not in counts
    never = _epoch_means({k: 0.0 for k in keys}, {}, 5, keys)
    assert math.isnan(never["slot_recon_shuffled"]) and math.isnan(never["slot_recon_active"]) and never["loss"] == 0.0
