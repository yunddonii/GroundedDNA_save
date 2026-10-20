"""(2026-10-12, K1') --text_code_kl_share / --text_code_kl_share_tau / --text_code_kl_path.

CPU only. Real parser, the real DNACodonHashLoss methods on synthetic tensors, the real model (fake CLIP shell, cached
path), the real trainer validator and gate. No dataset, cache or GPU.

Pinned:
  (1) parser defaults (share 0.0, tau 0.0, path 'text') and closed choices;
  (2) share 0 never enters the sharing branch and equals the v144 computation recomputed here; share > 0 does enter it;
  (3) hand-computed soft targets on 3 rows: the nearest caption-bearing mate gets the weight, the row itself and rows
      without a caption get none, a row with no eligible mate keeps its own target, weights sum to 1;
  (4) the criterion forward on real model outputs: path 'text' feeds the caption forward's slot tokens to the term,
      path 'notext' feeds outputs_notext's and refuses a missing outputs_notext;
  (5) the model exposes text_part_transformed (the caption features after the text transform, detached, equal to the
      raw cached features when no transform is configured) and has_text_mask; both None without captions;
  (6) the quantizer's one-shot EMA skip leaves the codebook and the revival counter unchanged and is consumed by one call;
  (7) the validator truth table; (8) main() calls it right after the routing-key validator and before the model;
  (9) the K1'd gate.
"""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _k1d_should_run, _validate_text_code_kl_share_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

_B, _M, _K, _D, _DP = 3, 2, 4, 5, 3


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv: str) -> DNACodonHashLoss:
    return DNACodonHashLoss(_args("--lambda_text_code_kl", "0.1", "--hash_target_mode", "siglip_cos", *argv))


def _synthetic(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(_B, _M, _D, generator=g, requires_grad=True)
    t = torch.randn(_B, _M, _D, generator=g)
    cb = torch.randn(_M, _K, _D, generator=g)
    feats = torch.tensor([[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [0.0, 0.0, 1.0]]).unsqueeze(1).repeat(1, _M, 1)  # [B, M, Dp]
    return z, t, cb, feats


def _v144(crit: DNACodonHashLoss, z, t, cb, p_t_override=None):
    """The v144 term recomputed independently (no confidence threshold, all codebooks)."""
    tau_v, tau_t = crit.text_code_kl_tau_v, crit.text_code_kl_tau_t
    zn, tn, cn = F.normalize(z, dim=-1), F.normalize(t, dim=-1), F.normalize(cb, dim=-1)
    tot = []
    for m in range(_M):
        lv = zn[:, m] @ cn[m].T / tau_v
        p_t = F.softmax(tn[:, m] @ cn[m].T / tau_t, dim=-1) if p_t_override is None else p_t_override[m]
        conf = (1 - (-(p_t * p_t.clamp_min(1e-8).log()).sum(-1)) / torch.log(torch.tensor(float(_K)))).clamp(0, 1)
        kl = F.kl_div(F.log_softmax(lv, dim=-1), p_t, reduction="none").sum(-1)
        tot.append((kl * conf).mean())
    return torch.stack(tot).mean()


# ------------------------------------------------------------------ (1) parser
def test_parser_defaults_and_choices():
    a = _args()
    assert a.text_code_kl_share == 0.0 and a.text_code_kl_share_tau == 0.0 and a.text_code_kl_path == "text"
    assert _args("--text_code_kl_path", "notext").text_code_kl_path == "notext"
    with pytest.raises(SystemExit):
        _args("--text_code_kl_path", "both")


# ------------------------------------------------------------------ (2) share 0 = v144, branch inert
def test_share_zero_is_the_v144_term_and_never_calls_the_sharing_branch(monkeypatch):
    crit = _crit()
    z, t, cb, feats = _synthetic()
    monkeypatch.setattr(crit, "_text_code_kl_soft_targets", lambda *a, **k: (_ for _ in ()).throw(AssertionError("branch entered")))
    got = crit._loss_text_code_kl_per_codebook(z, t, cb, share_feats=feats, share_mask=torch.ones(_B, dtype=torch.bool))
    assert torch.allclose(got, _v144(crit, z, t, cb), atol=1e-6)
    # without the new keyword arguments at all (the untouched v144 call shape)
    assert torch.equal(got, crit._loss_text_code_kl_per_codebook(z, t, cb))


def test_share_positive_enters_the_sharing_branch(monkeypatch):
    crit = _crit("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.05")
    z, t, cb, feats = _synthetic()
    called = []
    orig = crit._text_code_kl_soft_targets
    monkeypatch.setattr(crit, "_text_code_kl_soft_targets", lambda p, f, h: (called.append(1), orig(p, f, h))[1])
    crit._loss_text_code_kl_per_codebook(z, t, cb, share_feats=feats, share_mask=torch.ones(_B, dtype=torch.bool))
    assert len(called) == _M
    with pytest.raises(ValueError, match="text_part_transformed"):
        crit._loss_text_code_kl_per_codebook(z, t, cb, share_feats=None)
    with pytest.raises(ValueError, match="slots"):
        crit._loss_text_code_kl_per_codebook(z, t, cb, share_feats=feats[:, :1])


# ------------------------------------------------------------------ (3) hand-computed soft targets
def _weights(feats_m, has_text, tau):
    f = F.normalize(feats_m, dim=-1); sim = f @ f.T / tau
    B = sim.shape[0]; W = torch.zeros(B, B)
    for i in range(B):
        mates = [j for j in range(B) if j != i and bool(has_text[j])]
        if mates:
            e = torch.exp(sim[i, mates] - sim[i, mates].max()); W[i, mates] = e / e.sum()
    return W


@pytest.mark.parametrize("has_text", [[True, True, True], [True, True, False], [True, False, False]])
def test_soft_targets_match_the_hand_computation(has_text):
    crit = _crit("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.05")
    _, _, _, feats = _synthetic()
    g = torch.Generator().manual_seed(3)
    p_t = F.softmax(torch.randn(_B, _K, generator=g), dim=-1)
    ht = torch.tensor(has_text)
    got = crit._text_code_kl_soft_targets(p_t, feats[:, 0], ht)
    W = _weights(feats[:, 0], ht, 0.05)
    expected = torch.zeros_like(p_t)
    for i in range(_B):
        if W[i].sum() > 0:
            expected[i] = 0.5 * p_t[i] + 0.5 * (W[i] @ p_t)
        else:
            expected[i] = p_t[i]                       # no eligible mate -> own target
    assert torch.allclose(got, expected, atol=1e-6)
    assert torch.allclose(got.sum(-1), torch.ones(_B), atol=1e-6)
    assert not got.requires_grad
    if has_text == [True, True, True]:
        assert W[0, 1] > 0.99 and W[0, 2] < 0.01      # the near-identical phrase takes the weight
    if has_text == [True, False, False]:
        assert torch.equal(got[0], p_t[0])             # row 0 has no caption-bearing mate


def test_soft_targets_without_a_mask_treat_every_row_as_captioned():
    crit = _crit("--text_code_kl_share", "0.3", "--text_code_kl_share_tau", "0.1")
    _, _, _, feats = _synthetic()
    p_t = F.softmax(torch.randn(_B, _K), dim=-1)
    a = crit._text_code_kl_soft_targets(p_t, feats[:, 0], None)
    b = crit._text_code_kl_soft_targets(p_t, feats[:, 0], torch.ones(_B, dtype=torch.bool))
    assert torch.equal(a, b)


def test_sharing_changes_the_loss_exactly_as_the_mixed_target_does():
    crit = _crit("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.05")
    z, t, cb, feats = _synthetic()
    ht = torch.ones(_B, dtype=torch.bool)
    got = crit._loss_text_code_kl_per_codebook(z, t, cb, share_feats=feats, share_mask=ht)
    tn, cn = F.normalize(t, dim=-1), F.normalize(cb, dim=-1)
    mixed = [crit._text_code_kl_soft_targets(F.softmax(tn[:, m] @ cn[m].T / crit.text_code_kl_tau_t, dim=-1), feats[:, m], ht)
             for m in range(_M)]
    assert torch.allclose(got, _v144(crit, z, t, cb, p_t_override=mixed), atol=1e-6)
    assert not torch.allclose(got, _v144(crit, z, t, cb))


# ------------------------------------------------------------------ (4) criterion forward on real model outputs
def _model_outputs():
    m = _build(_model_args(adapter_dropout=0.0))
    inputs = _inputs()
    out = _forward(m, inputs, with_text=True)
    out_nt = _forward(m, inputs, with_text=False)
    return m, out, out_nt


def _record_z(crit, store):
    orig = crit._loss_text_code_kl_per_codebook

    def rec(z_visual, z_text, codebooks, **kw):
        store.append(z_visual); return orig(z_visual, z_text, codebooks, **kw)
    crit._loss_text_code_kl_per_codebook = rec


def test_criterion_path_text_uses_the_caption_forward_and_notext_uses_the_extra_forward():
    _, out, out_nt = _model_outputs()
    assert out["text_part_transformed"] is not None and out_nt["text_part_transformed"] is None
    store_t: list = []
    crit_t = _crit("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.05"); _record_z(crit_t, store_t)
    crit_t(outputs=out, outputs_notext=out_nt, epoch=0)
    assert len(store_t) == 1 and store_t[0] is out["semantic_visual_tokens"]
    store_n: list = []
    crit_n = _crit("--text_code_kl_path", "notext"); _record_z(crit_n, store_n)
    crit_n(outputs=out, outputs_notext=out_nt, epoch=0)
    assert len(store_n) == 1 and store_n[0] is out_nt["semantic_visual_tokens"]
    with pytest.raises(ValueError, match="outputs_notext"):
        crit_n(outputs=out, outputs_notext=None, epoch=0)
    # the default path with no outputs_notext is the old behaviour
    store_d: list = []
    crit_d = _crit(); _record_z(crit_d, store_d)
    crit_d(outputs=out, outputs_notext=None, epoch=0)
    assert len(store_d) == 1 and store_d[0] is out["semantic_visual_tokens"]


def test_criterion_share_on_real_outputs_differs_from_share_zero_only_through_text_code_kl():
    _, out, out_nt = _model_outputs()
    base = _crit()(outputs=out, outputs_notext=None, epoch=0)
    shared = _crit("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.05")(outputs=out, outputs_notext=None, epoch=0)
    assert not torch.allclose(base["loss_text_code_kl"], shared["loss_text_code_kl"])
    for k in base:
        if k.startswith("loss_") and k not in ("loss", "loss_text_code_kl") and torch.is_tensor(base[k]):
            assert torch.allclose(base[k], shared[k]), k


# ------------------------------------------------------------------ (5) model outputs
def test_model_exposes_transformed_caption_features_and_the_has_text_mask():
    m = _build(_model_args(adapter_dropout=0.0))
    inputs = _inputs()
    out = _forward(m, inputs, with_text=True)
    tp = out["text_part_transformed"]
    assert tp is not None and not tp.requires_grad
    # no text transform configured in the fake model -> the transformed features are the cached raw ones
    assert torch.equal(tp, inputs["cached_text_part_raw"])
    assert torch.equal(out["has_text_mask"], torch.ones(inputs["cached_text_part_raw"].shape[0], dtype=torch.bool))
    out_nt = _forward(m, inputs, with_text=False)
    assert out_nt["text_part_transformed"] is None
    assert out_nt["has_text_mask"] is not None and not bool(out_nt["has_text_mask"].any())


# ------------------------------------------------------------------ (6) quantizer one-shot EMA skip
def test_ema_skip_once_leaves_the_codebook_unchanged_and_is_consumed():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"))
    inputs = _inputs()
    q = m.quantizer
    assert q.update_mode == "ema" and m.training
    _forward(m, inputs, with_text=False)                       # warm-up: a first EMA write
    before = q.codebooks.detach().clone(); step = int(q._revive_step.item())
    q._ema_skip_once = True
    _forward(m, inputs, with_text=False)
    assert torch.equal(q.codebooks, before), "the skipped forward wrote the codebook"
    assert int(q._revive_step.item()) == step
    assert q._ema_skip_once is False                            # consumed
    _forward(m, dict(inputs, cached_visual_tokens_raw=inputs["cached_visual_tokens_raw"] * 3.0), with_text=False)
    assert not torch.equal(q.codebooks, before), "the next forward must write again"


def test_ema_skip_default_absent_is_a_normal_forward():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"))
    inputs = _inputs(); q = m.quantizer
    _forward(m, inputs, with_text=False)
    before = q.codebooks.detach().clone()
    _forward(m, dict(inputs, cached_visual_tokens_raw=inputs["cached_visual_tokens_raw"] * 3.0), with_text=False)
    assert not torch.equal(q.codebooks, before)


# ------------------------------------------------------------------ (7) validator
def test_validator_passes_defaults_and_the_intended_arms():
    _validate_text_code_kl_share_args(_args())
    _validate_text_code_kl_share_args(_args("--lambda_text_code_kl", "0.1", "--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.02"))
    _validate_text_code_kl_share_args(_args("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext"))
    _validate_text_code_kl_share_args(_args("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext",
                                            "--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.02"))


@pytest.mark.parametrize("argv, needle", [
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_share", "1.0", "--text_code_kl_share_tau", "0.02"), "in \\[0, 1\\)"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_share", "-0.1", "--text_code_kl_share_tau", "0.02"), "in \\[0, 1\\)"),
    (("--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.02"), "inert"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_share", "0.5"), "share_tau"),
    (("--text_code_kl_path", "notext"), "inert"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext", "--disable_text_supervision"), "disable_text_supervision"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext", "--train_routing_mode", "codebook_mean"), "codebook_mean"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext", "--lambda_path_consistency", "0.1", "--text_dropout_p", "1.0"),
     "path_consistency"),
    (("--lambda_text_code_kl", "0.1", "--text_code_kl_path", "notext", "--eval_routing_mode", "text_prototype"), "text_prototype"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_text_code_kl_share_args(_args(*argv))


def test_validator_reports_every_problem_not_only_the_first():
    with pytest.raises(ValueError) as e:
        _validate_text_code_kl_share_args(SimpleNamespace(text_code_kl_share=0.5, text_code_kl_share_tau=0.0,
                                                          text_code_kl_path="notext", lambda_text_code_kl=0.0))
    msg = str(e.value)
    assert "share_tau" in msg and msg.count("inert") == 2


def test_loss_constructor_refuses_the_same_bad_values():
    with pytest.raises(ValueError):
        DNACodonHashLoss(SimpleNamespace(text_code_kl_share=1.0, text_code_kl_share_tau=0.1))
    with pytest.raises(ValueError):
        DNACodonHashLoss(SimpleNamespace(text_code_kl_share=0.5, text_code_kl_share_tau=0.0))


# ------------------------------------------------------------------ (8) call order in main()
def test_main_calls_the_validator_after_the_routing_key_validator_and_before_the_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main))
    named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_text_code_kl_share_args", [])) == 1
    me = named["_validate_text_code_kl_share_args"][0]
    assert min(named["_validate_routing_key_source_args"]) < me < min(named["set_random_seed"])
    assert me < min(named["SigLIP2SemanticOTModel"])


# ------------------------------------------------------------------ (9) K1'd gate
@pytest.mark.parametrize("using_cache, active, expect", [(True, True, True), (False, True, False), (True, False, False), (False, False, False)])
def test_k1d_gate(using_cache, active, expect):
    assert _k1d_should_run(using_cache, active) is expect
