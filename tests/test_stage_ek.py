"""(2026-12-08, stage EK) --dna_entropy_weight (BU0DE0) and --text_code_kl_geometry (BU0TKE).

CPU only. Real parser, the real DNACodonHashLoss methods on synthetic tensors, the real trainer validator. No dataset or GPU.
Pinned:
  (1) parser defaults (1.0 / cosine) and closed choices;
  (2) _loss_dna: default = entropy + eta x balance recomputed here; weight 0 -> exactly eta x balance; weight .5 -> .5 ent + eta bal;
      loss_entropy / loss_base_balance are reported unweighted;
  (3) the cosine (default) text_code_kl equals the v144 recomputation and never calls the Euclidean helper;
  (4) the Euclidean term equals an independent computation (torch.cdist, detached scales), value and gradient;
  (5) every row's Euclidean argmax over active codewords = the quantizer-style Euclidean argmin;
  (6) codewords of equal norm -> the Euclidean term equals the cosine term;
  (7) inactive codewords get no mass; a codebook without an active codeword is refused;
  (8) the validator truth table; (9) main() calls it after the text_code_kl_share validator and before the seed / model.
"""
from __future__ import annotations

import ast
import inspect
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_ek_args

_B, _M, _K, _D = 6, 3, 5, 7


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv: str) -> DNACodonHashLoss:
    return DNACodonHashLoss(_args("--lambda_text_code_kl", "0.1", "--hash_target_mode", "siglip_cos", *argv))


def _synthetic(seed: int = 0, scale_t: float = 3.0):
    g = torch.Generator().manual_seed(seed)
    z = (torch.randn(_B, _M, _D, generator=g) * 4.0).requires_grad_(True)
    t = torch.randn(_B, _M, _D, generator=g) * scale_t
    cb = torch.randn(_M, _K, _D, generator=g) * (1.0 + 2.0 * torch.rand(_M, _K, 1, generator=g))   # unequal codeword norms
    return z, t, cb


def _reference(crit, z, t, cb, geometry, active=None):
    """Independent recomputation of the whole term (no threshold), cosine or Euclidean logits."""
    tot = []
    for m in range(_M):
        act = torch.ones(_K, dtype=torch.bool) if active is None else active[m]
        if geometry == "cosine":
            lv = F.normalize(z[:, m], dim=-1) @ F.normalize(cb[m], dim=-1).T / crit.text_code_kl_tau_v
            lt = F.normalize(t[:, m], dim=-1) @ F.normalize(cb[m], dim=-1).T / crit.text_code_kl_tau_t
        else:
            s = torch.sqrt((cb[m][act].norm(dim=-1) ** 2).mean())
            lv = -torch.cdist(z[:, m], cb[m]) ** 2 / (2 * crit.text_code_kl_tau_v * z[:, m].detach().norm(dim=-1, keepdim=True) * s)
            lt = -torch.cdist(t[:, m], cb[m]) ** 2 / (2 * crit.text_code_kl_tau_t * t[:, m].norm(dim=-1, keepdim=True) * s)
        lv = lv.masked_fill(~act.unsqueeze(0), -1e9)
        lt = lt.masked_fill(~act.unsqueeze(0), -1e9)
        p_t = F.softmax(lt, dim=-1)
        conf = (1 - (-(p_t * p_t.clamp_min(1e-8).log()).sum(-1)) / math.log(_K)).clamp(0, 1)
        kl = F.kl_div(F.log_softmax(lv, dim=-1), p_t, reduction="none").sum(-1)
        tot.append((kl * conf).mean())
    return torch.stack(tot).mean()


# ------------------------------------------------------------------ (1) parser
def test_parser_defaults_and_choices():
    a = _args()
    assert a.dna_entropy_weight == 1.0 and a.text_code_kl_geometry == "cosine"
    assert _args("--text_code_kl_geometry", "euclidean").text_code_kl_geometry == "euclidean"
    assert _args("--dna_entropy_weight", "0.0").dna_entropy_weight == 0.0
    with pytest.raises(SystemExit):
        _args("--text_code_kl_geometry", "l1")


# ------------------------------------------------------------------ (2) _loss_dna
def _u(seed=1):
    g = torch.Generator().manual_seed(seed)
    return F.softmax(torch.randn(8, 15, 4, generator=g) * 2.0, dim=-1)


def test_dna_default_is_entropy_plus_eta_balance():
    crit = _crit("--eta_base_balance", "0.3")
    u = _u()
    out = crit._loss_dna(u)
    ent = (-(u * (u + crit.eps).log()).sum(-1)).mean()
    bal = F.kl_div((u.mean(0) + crit.eps).log(), torch.full((15, 4), 0.25), reduction="batchmean")
    assert torch.allclose(out["loss_entropy"], ent, rtol=0, atol=1e-7)
    assert torch.allclose(out["loss_base_balance"], bal, rtol=0, atol=1e-7)
    assert torch.equal(out["loss_dna"], out["loss_entropy"] + 0.3 * out["loss_base_balance"])


def test_dna_entropy_weight_zero_keeps_only_eta_balance():
    crit = _crit("--eta_base_balance", "0.3", "--dna_entropy_weight", "0.0")
    out = crit._loss_dna(_u())
    assert torch.equal(out["loss_dna"], 0.3 * out["loss_base_balance"])
    assert float(out["loss_entropy"]) > 0.0                     # still computed and reported, unweighted
    base = _crit("--eta_base_balance", "0.3")._loss_dna(_u())
    assert torch.equal(out["loss_entropy"], base["loss_entropy"]) and torch.equal(out["loss_base_balance"], base["loss_base_balance"])


def test_dna_entropy_weight_half():
    crit = _crit("--eta_base_balance", "0.3", "--dna_entropy_weight", "0.5")
    out = crit._loss_dna(_u())
    assert torch.allclose(out["loss_dna"], 0.5 * out["loss_entropy"] + 0.3 * out["loss_base_balance"], rtol=0, atol=1e-7)


def test_dna_entropy_weight_zero_gradient_is_balance_only():
    crit0 = _crit("--eta_base_balance", "0.3", "--dna_entropy_weight", "0.0")
    lg = torch.randn(8, 15, 4, generator=torch.Generator().manual_seed(3), requires_grad=True)
    crit0._loss_dna(F.softmax(lg, -1))["loss_dna"].backward()
    g0 = lg.grad.clone()
    lg.grad = None
    u = F.softmax(lg, -1)
    (0.3 * F.kl_div((u.mean(0) + crit0.eps).log(), torch.full((15, 4), 0.25), reduction="batchmean")).backward()
    assert torch.allclose(g0, lg.grad, rtol=0, atol=1e-9)


# ------------------------------------------------------------------ (3) cosine default unchanged
def test_cosine_default_equals_v144_and_never_uses_the_euclidean_helper(monkeypatch):
    crit = _crit()
    assert crit.text_code_kl_geometry == "cosine"

    def boom(*a, **k):
        raise AssertionError("euclidean helper called on the cosine path")
    monkeypatch.setattr(DNACodonHashLoss, "_tck_euclidean_logits", staticmethod(boom))
    z, t, cb = _synthetic()
    got = crit._loss_text_code_kl_per_codebook(z, t, cb)
    assert torch.allclose(got, _reference(crit, z, t, cb, "cosine"), rtol=1e-6, atol=1e-7)


# ------------------------------------------------------------------ (4) Euclidean = independent computation
def test_euclidean_value_and_gradient_match_an_independent_computation():
    crit = _crit("--text_code_kl_geometry", "euclidean")
    z, t, cb = _synthetic(seed=5)
    got = crit._loss_text_code_kl_per_codebook(z, t, cb)
    got.backward()
    g_got = z.grad.clone()
    z.grad = None
    ref = _reference(crit, z, t, cb, "euclidean")
    ref.backward()
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-6), (float(got), float(ref))
    assert torch.allclose(g_got, z.grad, rtol=1e-4, atol=1e-6)
    cos = _reference(crit, z, t, cb, "cosine")
    assert not torch.allclose(got, cos, rtol=1e-3, atol=1e-4)           # unequal codeword norms -> a different term


# ------------------------------------------------------------------ (5) mode = Euclidean argmin
def test_euclidean_mode_is_the_quantizer_argmin_over_active_codewords():
    g = torch.Generator().manual_seed(11)
    z = torch.randn(400, 9, generator=g) * 5.0
    C = torch.randn(12, 9, generator=g) * (0.5 + 3.0 * torch.rand(12, 1, generator=g))
    active = torch.ones(12, dtype=torch.bool)
    active[[2, 7]] = False
    lg = DNACodonHashLoss._tck_euclidean_logits(z, C, active, 0.07)
    lg = lg.masked_fill(~active.unsqueeze(0), -float("inf"))
    d = ((z.unsqueeze(1) - C.unsqueeze(0)) ** 2).sum(-1).masked_fill(~active.unsqueeze(0), float("inf"))
    assert torch.equal(lg.argmax(-1), d.argmin(-1))
    cos = (F.normalize(z, dim=-1) @ F.normalize(C, dim=-1).T).masked_fill(~active.unsqueeze(0), -float("inf"))
    assert not torch.equal(cos.argmax(-1), d.argmin(-1))                 # the two geometries do disagree on these rows


# ------------------------------------------------------------------ (6) equal codeword norms -> cosine term
def test_equal_codeword_norms_give_the_cosine_term():
    crit_e, crit_c = _crit("--text_code_kl_geometry", "euclidean"), _crit()
    z, t, cb = _synthetic(seed=7)
    cb = F.normalize(cb, dim=-1) * 2.5                                    # every codeword norm 2.5; token norms vary
    e = crit_e._loss_text_code_kl_per_codebook(z, t, cb)
    c = crit_c._loss_text_code_kl_per_codebook(z, t, cb)
    assert torch.allclose(e, c, rtol=1e-5, atol=1e-6), (float(e), float(c))


# ------------------------------------------------------------------ (7) masking
def test_inactive_codewords_get_no_mass_and_an_empty_codebook_is_refused():
    crit = _crit("--text_code_kl_geometry", "euclidean")
    z, t, cb = _synthetic(seed=9)
    active = torch.ones(_M, _K, dtype=torch.bool)
    active[:, 0] = False
    got = crit._loss_text_code_kl_per_codebook(z, t, cb, codebook_active_mask=active)
    assert torch.allclose(got, _reference(crit, z, t, cb, "euclidean", active), rtol=1e-5, atol=1e-6)
    active[1, :] = False
    with pytest.raises(ValueError, match="no active codeword"):
        crit._loss_text_code_kl_per_codebook(z, t, cb, codebook_active_mask=active)


def test_far_negative_logits_never_let_the_inactive_sentinel_win():
    """(supervision 46, item 3) z = 0 with unit codewords and tau .1 gives raw logits near -5e12, far below the caller's -1e9
    sentinel; the row shift keeps the active support on top: inactive mass exactly 0, the loss finite."""
    C = F.normalize(torch.randn(4, 6, generator=torch.Generator().manual_seed(2)), dim=-1)
    active = torch.tensor([True, True, False, True])
    z = torch.zeros(3, 6)
    lg = DNACodonHashLoss._tck_euclidean_logits(z, C, active, 0.1)
    p = F.softmax(torch.where(active.unsqueeze(0), lg, torch.full_like(lg, -1e9)), dim=-1)
    assert float(p[:, ~active].sum()) == 0.0 and torch.isfinite(p).all()
    assert torch.allclose(p[:, active].sum(-1), torch.ones(3))
    crit = _crit("--text_code_kl_geometry", "euclidean")
    zz = torch.zeros(2, 1, 6, requires_grad=True)
    got = crit._loss_text_code_kl_per_codebook(zz, torch.randn(2, 1, 6), C.unsqueeze(0), codebook_active_mask=active.unsqueeze(0))
    got.backward()
    assert torch.isfinite(got) and torch.isfinite(zz.grad).all()


def test_non_finite_active_logits_are_refused():
    C = torch.randn(4, 6)
    z = torch.randn(2, 6)
    z[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite logit"):
        DNACodonHashLoss._tck_euclidean_logits(z, C, None, 0.1)


# ------------------------------------------------------------------ (8) validator
def test_validator_accepts_defaults_and_the_two_arms():
    _validate_ek_args(_args())
    _validate_ek_args(_args("--dna_entropy_weight", "0.0"))
    _validate_ek_args(_args("--lambda_text_code_kl", "0.1", "--text_code_kl_geometry", "euclidean"))


@pytest.mark.parametrize("argv, msg", [
    (("--dna_entropy_weight", "-1.0"), "finite and >= 0"),
    (("--dna_entropy_weight", "nan"), "finite and >= 0"),
    (("--dna_entropy_weight", "0.0", "--lambda_dna", "0.0"), "needs --lambda_dna > 0"),
    (("--text_code_kl_geometry", "euclidean"), "needs --lambda_text_code_kl > 0"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_geometry", "euclidean", "--vq_distance_mode", "cosine"),
     "needs --vq_distance_mode euclidean"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_geometry", "euclidean", "--text_code_kl_share", "0.5"), "text_code_kl_share"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_geometry", "euclidean", "--text_code_kl_target", "caption_centroid"),
     "text_code_kl_target"),
])
def test_validator_refusals(argv, msg):
    with pytest.raises(ValueError, match=msg):
        _validate_ek_args(_args(*argv))


def test_validator_refuses_an_unknown_geometry_on_a_namespace():
    with pytest.raises(ValueError, match="cosine or euclidean"):
        _validate_ek_args(SimpleNamespace(dna_entropy_weight=1.0, text_code_kl_geometry="l1"))


def test_criterion_refuses_an_unknown_geometry():
    a = _args("--lambda_text_code_kl", "0.1")
    a.text_code_kl_geometry = "l1"
    with pytest.raises(ValueError, match="unknown value"):
        DNACodonHashLoss(a)


# ------------------------------------------------------------------ (9) call order in main()
def test_main_calls_the_validator_after_the_share_validator_and_before_the_seed_and_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main))
    named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_ek_args", [])) == 1
    me = named["_validate_ek_args"][0]
    assert min(named["_validate_text_code_kl_share_args"]) < me < min(named["set_random_seed"])
    assert me < min(named["SigLIP2SemanticOTModel"])
