"""(2026-10-28, addenda SN / TC) two single changes to the per-slot visual-token NT-Xent (cibhash):

  SN  --cibhash_slot_negatives {none, local}: the other local slots of the same image (both views) join the candidates of
      the local terms at the static temperature; the positive and the same-slot candidates are unchanged.
  TC  --cibhash_dynamic_tau_space centered: the dynamic temperature reads raw caption features minus the per-slot
      whitening mean (model output `text_part_centered`), instead of the raw features.

Drives the real parser, the real DNACodonHashLoss, the real model forward (synthetic CLIP) and the real startup validator.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_cibhash_path_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_text_whiten_per_slot import _args as _ws_args, _write_npz  # noqa: E402

_B, _M, _D = 6, 5, 8
BASE = ("--hash_target_mode", "siglip_cos", "--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token",
        "--cibhash_dynamic_tau", "--cibhash_dynamic_tau_alpha", "0.3", "--cibhash_dynamic_tau_skip_global", "--use_paired_aug_ntxent")


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv):
    return DNACodonHashLoss(_args(*BASE, *argv))


def _views(seed=0, copies=False):
    g = torch.Generator().manual_seed(seed)
    v1 = torch.randn(_B, _M, _D, generator=g)
    if copies:                                  # every local slot carries the same token as slot 1
        v1[:, 2:] = v1[:, 1:2]
    v2 = v1 + 0.1 * torch.randn(_B, _M, _D, generator=g)
    if copies:
        v2[:, 2:] = v2[:, 1:2]
    return v1, v2


def _expected_local_term(v1, v2, m, T, text=None, alpha=0.0, slot_negatives="none"):
    """Hand computation of one local term."""
    v = F.normalize(torch.cat([v1[:, m], v2[:, m]]), dim=-1); sim = v @ v.T
    if text is not None:
        t = F.normalize(text[:, m].float(), dim=-1); tau = T * (1 + alpha * (t @ t.T).clamp(-1, 1).repeat(2, 2))
        sim = sim / tau
    else:
        sim = sim / T
    sim = sim.masked_fill(torch.eye(2 * _B, dtype=torch.bool), -1e9)
    if slot_negatives == "local":       # row r (image r mod B) gets the other local slots of its own image, both views
        extra = torch.zeros(2 * _B, 2 * (_M - 2))
        for r in range(2 * _B):
            i = r % _B
            cand = [v1[i, mm] for mm in range(1, _M) if mm != m] + [v2[i, mm] for mm in range(1, _M) if mm != m]
            extra[r] = torch.stack([F.cosine_similarity(v[r], c, dim=0) for c in cand]) / T
        sim = torch.cat([sim, extra], dim=1)
    pos = torch.cat([torch.arange(_B, 2 * _B), torch.arange(0, _B)])
    return F.cross_entropy(sim, pos)


def _expected(v1, v2, T, text=None, alpha=0.0, slot_negatives="none"):
    glob = _expected_local_term(v1, v2, 0, T)                                     # global: static T, instance only
    loc = [_expected_local_term(v1, v2, m, T, text, alpha, slot_negatives) for m in range(1, _M)]
    return torch.stack([glob, *loc]).mean()


# ------------------------------------------------------------------ parser / constructor
def test_parser_defaults_and_choices():
    a = _args()
    assert a.cibhash_slot_negatives == "none" and a.cibhash_dynamic_tau_space == "raw"
    assert _args("--cibhash_slot_negatives", "local").cibhash_slot_negatives == "local"
    assert _args("--cibhash_dynamic_tau_space", "centered").cibhash_dynamic_tau_space == "centered"
    with pytest.raises(SystemExit):
        _args("--cibhash_slot_negatives", "all")
    with pytest.raises(SystemExit):
        _args("--cibhash_dynamic_tau_space", "whitened")


def test_loss_constructor_refuses_bad_values():
    with pytest.raises(ValueError, match="cibhash_slot_negatives"):
        DNACodonHashLoss(SimpleNamespace(cibhash_slot_negatives="all"))
    with pytest.raises(ValueError, match="cibhash_dynamic_tau_space"):
        DNACodonHashLoss(SimpleNamespace(cibhash_dynamic_tau_space="whitened"))


# ------------------------------------------------------------------ SN: the method
def test_default_is_the_legacy_term_and_matches_the_hand_computation():
    v1, v2 = _views(); crit = _crit()
    got, _ = crit._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3)
    assert torch.allclose(got, _expected(v1, v2, 0.3), atol=1e-6)
    got2, _ = crit._loss_cibhash_visual_per_codebook(v1, v2, temperature=0.3, slot_negatives="none")
    assert torch.equal(got, got2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_local_appends_the_other_local_slots_at_the_static_temperature(dynamic):
    v1, v2 = _views(1); crit = _crit()
    text = torch.randn(_B, _M, 4, generator=torch.Generator().manual_seed(3)) if dynamic else None
    kw = dict(temperature=0.3, text_part_raw=text, dynamic_tau_alpha=0.3 if dynamic else 0.0, dynamic_tau_skip_global=True)
    got, _ = crit._loss_cibhash_visual_per_codebook(v1, v2, slot_negatives="local", **kw)
    want = _expected(v1, v2, 0.3, text, 0.3 if dynamic else 0.0, slot_negatives="local")
    assert torch.allclose(got, want, atol=1e-6)
    legacy, _ = crit._loss_cibhash_visual_per_codebook(v1, v2, slot_negatives="none", **kw)
    assert got > legacy                     # extra candidates can only add to the denominator


def test_local_penalises_identical_slots_and_the_global_term_is_untouched():
    crit = _crit()
    d1, d2 = _views(2); c1, c2 = _views(2, copies=True)
    f = lambda a, b, s: crit._loss_cibhash_visual_per_codebook(a, b, temperature=0.3, slot_negatives=s)[0]
    gap_copies = f(c1, c2, "local") - f(c1, c2, "none")
    gap_distinct = f(d1, d2, "local") - f(d1, d2, "none")
    assert gap_copies > gap_distinct + 0.5, (float(gap_copies), float(gap_distinct))
    # the global slot's own term is the same under both settings
    g_none = _expected_local_term(d1, d2, 0, 0.3)
    assert torch.allclose(f(d1, d2, "local") * _M - sum(_expected_local_term(d1, d2, m, 0.3, slot_negatives="local") for m in range(1, _M)),
                          g_none, atol=1e-5)


def test_local_sends_gradient_to_the_other_slots_of_the_same_image():
    v1, v2 = _views(4); v1.requires_grad_(True)
    crit = _crit()
    # only slot 1 and slot 2 non-trivial; read d(term of slot 1)/d(slot 2 tokens) through the full method with M = 3
    a1, a2 = v1[:, :3].detach().clone().requires_grad_(True), v2[:, :3].detach().clone()
    l_none = crit._loss_cibhash_visual_per_codebook(a1, a2, temperature=0.3, slot_negatives="none")[0]
    g_none = torch.autograd.grad(l_none, a1)[0][:, 2]
    l_loc = crit._loss_cibhash_visual_per_codebook(a1, a2, temperature=0.3, slot_negatives="local")[0]
    g_loc = torch.autograd.grad(l_loc, a1)[0][:, 2]
    assert not torch.allclose(g_none, g_loc), "slot 2 must receive gradient from slot 1's extra candidates"


# ------------------------------------------------------------------ wiring through the loss forward
def _outputs(model):
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1 * torch.randn_like(i1["cached_visual_tokens_raw"]))
    return _forward(model, i1, with_text=True), _forward(model, i2, with_text=True)


def _record(crit, store):
    orig = crit._loss_cibhash_visual_per_codebook

    def rec(sv1, sv2, **kw):
        store.append(kw); return orig(sv1, sv2, **kw)
    crit._loss_cibhash_visual_per_codebook = rec


def test_forward_passes_the_flag_and_default_is_none():
    out, out2 = _outputs(_build(_model_args(adapter_dropout=0.0)))
    for flag, want in (((), "none"), (("--cibhash_slot_negatives", "local"), "local")):
        store: list = []; crit = _crit(*flag); _record(crit, store)
        crit(outputs=out, outputs_view2=out2, epoch=0)
        assert len(store) == 1 and store[0]["slot_negatives"] == want


def test_slot_negatives_change_only_the_cibhash_term():
    out, out2 = _outputs(_build(_model_args(adapter_dropout=0.0)))
    a = _crit()(outputs=out, outputs_view2=out2, epoch=0)
    b = _crit("--cibhash_slot_negatives", "local")(outputs=out, outputs_view2=out2, epoch=0)
    assert not torch.allclose(a["loss_cibhash_ntxent"], b["loss_cibhash_ntxent"])
    for k in a:
        if k.startswith("loss_") and k not in ("loss", "loss_cibhash_ntxent") and torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k


# ------------------------------------------------------------------ TC: centered caption features
def test_model_emits_raw_minus_per_slot_mean_and_none_without_per_slot_whitening(tmp_path):
    npz, mu, _, _ = _write_npz(tmp_path, "w", per_slot=True)
    m = _build(_ws_args(npz, True, adapter_dropout=0.0), seed=0)
    inp = _inputs(5); out = _forward(m, inp, with_text=True)
    raw = out["text_global_feat"]
    assert out["text_part_centered"] is not None and not out["text_part_centered"].requires_grad
    assert torch.allclose(out["text_part_centered"], raw - torch.as_tensor(mu).unsqueeze(0), atol=1e-6)
    m0 = _build(_model_args(adapter_dropout=0.0)); assert _forward(m0, inp, with_text=True)["text_part_centered"] is None
    npz2, _, _, _ = _write_npz(tmp_path, "s", per_slot=False)
    m1 = _build(_ws_args(npz2, False, adapter_dropout=0.0), seed=0)
    assert _forward(m1, inp, with_text=True)["text_part_centered"] is None


def test_centered_space_hands_the_dynamic_tau_the_centered_features(tmp_path):
    npz, _, _, _ = _write_npz(tmp_path, "w", per_slot=True)
    out, out2 = _outputs(_build(_ws_args(npz, True, adapter_dropout=0.0), seed=0))
    for space, key in (("raw", "text_global_feat"), ("transformed", "text_part_transformed"), ("centered", "text_part_centered")):
        store: list = []; crit = _crit("--cibhash_dynamic_tau_space", space); _record(crit, store)
        crit(outputs=out, outputs_view2=out2, epoch=0)
        assert store[0]["text_part_raw"] is out[key], space
    a = _crit()(outputs=out, outputs_view2=out2, epoch=0)
    c = _crit("--cibhash_dynamic_tau_space", "centered")(outputs=out, outputs_view2=out2, epoch=0)
    assert not torch.allclose(a["loss_cibhash_ntxent"], c["loss_cibhash_ntxent"])


# ------------------------------------------------------------------ startup validator
WS = ("--text_embed_transform", "partial_whiten", "--text_whiten_per_slot")


def test_validator_passes_defaults_and_the_intended_arms():
    _validate_cibhash_path_args(_args())
    _validate_cibhash_path_args(_args(*BASE, *WS, "--cibhash_dynamic_tau_space", "centered"))
    _validate_cibhash_path_args(_args(*BASE, "--cibhash_slot_negatives", "local"))


@pytest.mark.parametrize("argv, needle", [
    ((*WS, "--cibhash_dynamic_tau_space", "centered"), "requires --cibhash_dynamic_tau"),
    ((*BASE, "--cibhash_dynamic_tau_space", "centered"), "partial_whiten"),
    ((*BASE, "--text_embed_transform", "partial_whiten", "--cibhash_dynamic_tau_space", "centered"), "text_whiten_per_slot"),
    (("--cibhash_ntxent_source", "visual_token", "--cibhash_slot_negatives", "local"), "lambda_cibhash_ntxent > 0"),
    (("--lambda_cibhash_ntxent", "1.0", "--cibhash_slot_negatives", "local"), "cibhash_ntxent_source visual_token"),
    ((*BASE, "--cibhash_mode", "global", "--cibhash_slot_negatives", "local"), "cibhash_mode per_codebook"),
    ((*BASE, "--cibhash_local_target", "axis_soft", "--cibhash_slot_negatives", "local"), "cibhash_local_target instance"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_cibhash_path_args(_args(*argv))
