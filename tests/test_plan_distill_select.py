"""(2026-10-22, stage V6 addendum Z: D3) --plan_distill_select kl_lowest / --plan_distill_keep: selective plan distillation.

CPU only. Real parser, real model (fake CLIP shell, cached path), real loss.

Pinned:
  (1) parser defaults 'all' / 1.0, refused choice;
  (2) the explicit default ('all', 1.0) gives the same loss dict as no flag (every tensor), kept fraction 0;
  (3) kl_lowest, keep 0.5: the plan loss equals the hand computation over the ceil(0.5 n_valid) lowest-KL patches per caption row
      (stable order), and the kept fraction is selected / valid;
  (4) only the selected patches send gradient to the student plan; the selection itself carries no gradient;
  (5) rows without a caption and student-routed rows (addendum Y) stay excluded before the selection; a row with one valid patch keeps it;
  (6) keep values near 1 and very small keep values: monotone in keep, at least one patch per row with any valid patch;
  (7) the loss refuses an unknown select value and keep outside (0, 1];
  (8) trainer validator refusals / acceptances; the log column exists only with kl_lowest.
"""
from __future__ import annotations

import math

import pytest
import torch

from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_free_router_args

from tests.test_student_ss import _crit, _forward, _inputs, _student_model  # noqa: E402

_PD = ("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--plan_distill_target", "premask")


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _out(seed=0, p=0.0, gen_seed=None):
    m = _student_model(p, seed=seed, gen_seed=gen_seed)
    torch.manual_seed(3)
    return _forward(m, _inputs(), with_text=True)


def _hand(out, keep, extra_valid=None):
    t = out["routing_matrix_premask"].detach().float(); s = out["free_plan_premask"].float()
    tr, sr = t.sum(-1, keepdim=True), s.sum(-1, keepdim=True)
    valid = tr.squeeze(-1) > 0
    if out.get("has_text_mask") is not None:
        valid = valid & out["has_text_mask"].bool().unsqueeze(-1)
    if extra_valid is not None:
        valid = valid & extra_valid
    tn, sn = t / tr.clamp_min(1e-12), s / sr.clamp_min(1e-12)
    kl = (tn * (tn.clamp_min(1e-12).log() - sn.clamp_min(1e-12).log())).sum(-1)
    sel = torch.zeros_like(valid)
    for b in range(kl.shape[0]):
        idx = [i for i in range(kl.shape[1]) if bool(valid[b, i])]
        if not idx:
            continue
        k = max(1, math.ceil(len(idx) * keep))
        idx.sort(key=lambda i: (float(kl[b, i]), i))
        for i in idx[:k]:
            sel[b, i] = True
    return kl, valid, sel


# ------------------------------------------------------------------ (1)
def test_parser_defaults_and_choices():
    a = _args()
    assert a.plan_distill_select == "all" and a.plan_distill_keep == 1.0
    assert _args("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5").plan_distill_select == "kl_lowest"
    with pytest.raises(SystemExit):
        _args("--plan_distill_select", "kl_highest")


# ------------------------------------------------------------------ (2)
def test_explicit_default_equals_no_flag():
    out = _out()
    r0 = _crit(*_PD)(outputs=out, outputs_notext=None, epoch=0)
    r1 = _crit(*_PD, "--plan_distill_select", "all", "--plan_distill_keep", "1.0")(outputs=out, outputs_notext=None, epoch=0)
    assert set(r0) == set(r1)
    n = 0
    for k in r0:
        if torch.is_tensor(r0[k]):
            assert torch.equal(r0[k], r1[k]), k; n += 1
    assert n > 10 and float(r0["plan_distill_kept_frac"]) == 0.0 and float(r0["loss_plan_distill"]) > 0.0


# ------------------------------------------------------------------ (3)
def test_kl_lowest_matches_the_hand_computation():
    out = _out()
    kl, valid, sel = _hand(out, 0.5)
    assert 0 < int(sel.sum()) < int(valid.sum())
    r = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")(outputs=out, outputs_notext=None, epoch=0)
    assert torch.allclose(r["loss_plan_distill"].float(), kl[sel].mean(), atol=1e-6)
    assert torch.allclose(r["plan_distill_kept_frac"].float(), sel.sum().float() / valid.sum().float(), atol=1e-7)
    r_all = _crit(*_PD)(outputs=out, outputs_notext=None, epoch=0)
    assert float(r["loss_plan_distill"]) < float(r_all["loss_plan_distill"])     # the low-KL half has the smaller mean


# ------------------------------------------------------------------ (4)
def test_only_selected_patches_send_gradient_to_the_student_plan():
    out = _out()
    sp = out["free_plan_premask"]
    _, valid, sel = _hand(out, 0.5)
    r = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")(outputs=out, outputs_notext=None, epoch=0)
    g = torch.autograd.grad(r["loss_plan_distill"], sp, retain_graph=True)[0]          # [B, N, L]
    rowg = g.abs().sum(-1)
    assert float(rowg[~sel].abs().max()) == 0.0
    assert bool((rowg[sel] > 0).all())
    assert not r["plan_distill_kept_frac"].requires_grad


# ------------------------------------------------------------------ (5)
def test_caption_and_student_rows_stay_excluded_before_selection():
    out = _out(p=0.5, gen_seed=7)
    srm = out["student_routed_mask"]
    assert srm is not None and 0 < int(srm.sum()) < srm.numel()
    kl, valid, sel = _hand(out, 0.5, extra_valid=~srm.unsqueeze(-1))
    r = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")(outputs=out, outputs_notext=None, epoch=0)
    assert not bool(sel[srm].any())
    assert torch.allclose(r["loss_plan_distill"].float(), kl[sel].mean(), atol=1e-6)
    assert int(valid.sum()) < valid.numel()                                    # the denominator is the valid count, not every entry
    assert torch.allclose(r["plan_distill_kept_frac"].float(), sel.sum().float() / valid.sum().float(), atol=1e-7)
    out2 = dict(out); out2["student_routed_mask"] = None
    ht = torch.ones(srm.shape[0], dtype=torch.bool); ht[0] = False
    out2["has_text_mask"] = ht
    kl2, valid2, sel2 = _hand(out2, 0.5)
    assert not bool(sel2[0].any())
    r2 = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")(outputs=out2, outputs_notext=None, epoch=0)
    assert torch.allclose(r2["loss_plan_distill"].float(), kl2[sel2].mean(), atol=1e-6)


def test_a_row_with_one_valid_patch_keeps_it():
    out = _out(); out = dict(out)
    t = out["routing_matrix_premask"].detach().clone(); t[0, 1:] = 0.0       # row 0: one patch with teacher mass
    out["routing_matrix_premask"] = t
    kl, valid, sel = _hand(out, 0.01)
    assert int(valid[0].sum()) == 1 and bool(sel[0, 0])
    r = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.01")(outputs=out, outputs_notext=None, epoch=0)
    assert torch.allclose(r["loss_plan_distill"].float(), kl[sel].mean(), atol=1e-6)


# ------------------------------------------------------------------ (6)
def test_kept_fraction_is_monotone_in_keep():
    out = _out(); fr = []
    for keep in (0.05, 0.3, 0.5, 0.8, 0.999):
        r = _crit(*_PD, "--plan_distill_select", "kl_lowest", "--plan_distill_keep", str(keep))(outputs=out, outputs_notext=None, epoch=0)
        fr.append(float(r["plan_distill_kept_frac"]))
        _, valid, sel = _hand(out, keep)
        assert bool((sel.sum(-1) >= (valid.sum(-1) > 0).long()).all())
    assert all(b >= a for a, b in zip(fr, fr[1:])) and fr[0] > 0.0 and fr[-1] == 1.0


# ------------------------------------------------------------------ (7)
@pytest.mark.parametrize("attr,val", [("plan_distill_select", "kl_highest"), ("plan_distill_keep", 0.0), ("plan_distill_keep", 1.5)])
def test_loss_refuses_bad_values(attr, val):
    a = _args("--hash_target_mode", "siglip_cos", *_PD)
    setattr(a, attr, val)
    with pytest.raises(ValueError):
        DNACodonHashLoss(a)


# ------------------------------------------------------------------ (8)
_ON = _PD + ("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5")


def test_validator_accepts():
    _validate_free_router_args(_args())
    _validate_free_router_args(_args(*_PD))
    _validate_free_router_args(_args(*_ON))


@pytest.mark.parametrize("argv,match", [
    (("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0.5"), "kl_lowest requires --free_router anchors"),
    (_PD + ("--plan_distill_select", "kl_lowest"), "keeps every patch"),
    (_PD + ("--plan_distill_keep", "0.5"), "requires --plan_distill_select kl_lowest"),
    (_PD + ("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "0"), r"must be in \(0, 1\]"),
    (_PD + ("--plan_distill_select", "kl_lowest", "--plan_distill_keep", "1.2"), r"must be in \(0, 1\]"),
])
def test_validator_refuses(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_free_router_args(_args(*argv))


def test_log_column_only_with_kl_lowest():
    assert "plan_distill_kept_frac" not in _build_active_loss_types(_args(*_PD))
    assert "plan_distill_kept_frac" in _build_active_loss_types(_args(*_ON))
