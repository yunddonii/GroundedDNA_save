"""(2026-10-22, text-path stage V6) --text_whiten_per_slot: one fixed (mu, W) per text_part column.

CPU only. Real parser, real model (fake CLIP shell, cached path), whitening npz files written to tmp_path with the meta the loader's
leakage check requires.

Pinned:
  (1) parser default False;
  (2) shared whitening (default) = hand computation adapter_m((x_m - mu) @ W) for every slot; per-slot = adapter_m((x_m - mu_m) @ W_m);
  (3) the property the arm exists for: with per-slot whitening and --axis_center none, changing slot k's caption leaves every other
      slot's routing anchor unchanged; with --axis_center anchors (the base) it changes them;
  (4) per-slot whitening is a fixed per-slot transform: two models that differ only in the per-slot (mu, W) of slot k differ only in
      slot k's text token;
  (5) refusals: per-slot flag with a shared npz, shared flag with a per-slot npz, per-slot without partial_whiten, wrong slot count,
      the shared _whiten(flat) under per-slot;
  (6) whitening buffers stay out of the state dict in both modes (checkpoints load across modes).
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import model_siglip2 as MS
from config import Config

from tests.test_train_routing_mode import _D_PROJ, _build, _forward, _inputs, _model_args  # noqa: E402

_M = MS.NUM_SEMANTIC_PARTS


def _write_npz(tmp_path, name, per_slot, seed=0, M=_M, D=_D_PROJ):
    g = np.random.default_rng(seed)
    def one():
        U, _ = np.linalg.qr(g.standard_normal((D, D)))
        return g.standard_normal(D).astype(np.float32), U.astype(np.float32), (g.random(D) + .1).astype(np.float32)
    if per_slot:
        parts = [one() for _ in range(M)]
        mu, U, S = (np.stack([p[i] for p in parts]) for i in range(3))
    else:
        mu, U, S = one()
    p = tmp_path / f"{name}.npz"; np.savez(p, mu=mu, U=U, S=S)
    rows = tmp_path / "rows.npy"; np.save(rows, np.arange(10))
    json.dump({"leakage_free_fit": True, "rows_used": 10, "row_index_npy": str(rows)}, open(str(p) + ".meta.json", "w"))
    return str(p), mu, U, S


def _W(U, S, g=0.25, eps=1e-5):
    return U @ np.diag((S + eps) ** (-g)) @ U.T


def _args(npz, per_slot, axis_center="none", **kw):
    return _model_args(per_slot_text_adapter=True, adapter_type="mlp", text_embed_transform="partial_whiten", text_whiten_npz=npz,
                       text_whiten_per_slot=per_slot, axis_center=axis_center, **kw)


def _router_anchors(model, inp):
    got = {}

    def hook(mod, args, kwargs):
        got.setdefault("t", kwargs["text_part_tokens"].detach().clone())
        return None
    h = model.router.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        _forward(model, inp, with_text=True)
    finally:
        h.remove()
    return got["t"]


# ------------------------------------------------------------------ (1)
def test_parser_default_is_shared():
    assert Config.build_parser().parse_args([]).text_whiten_per_slot is False


# ------------------------------------------------------------------ (2)
@pytest.mark.parametrize("per_slot", [False, True])
def test_text_tokens_match_hand_computation(tmp_path, per_slot):
    npz, mu, U, S = _write_npz(tmp_path, "w", per_slot)
    m = _build(_args(npz, per_slot), seed=0); inp = _inputs()
    out = _forward(m, inp, with_text=True)
    x = inp["cached_text_part_raw"].numpy()
    for s in range(_M):
        mu_s, W_s = (mu[s], _W(U[s], S[s])) if per_slot else (mu, _W(U, S))
        ref = m.text_adapter[s](torch.from_numpy(((x[:, s] - mu_s) @ W_s).astype(np.float32)))
        assert torch.allclose(out["text_part_tokens"][:, s], ref, atol=1e-5), s


# ------------------------------------------------------------------ (3)
def test_other_slots_anchors_do_not_move_without_axis_centering(tmp_path):
    npz, *_ = _write_npz(tmp_path, "w", True)
    inp = _inputs(); inp2 = {k: v.clone() for k, v in inp.items()}; inp2["cached_text_part_raw"][:, 2] += 1.0
    m = _build(_args(npz, True, "none"), seed=0)
    a, b = _router_anchors(m, inp), _router_anchors(m, inp2)
    assert a.shape[1] >= 4
    loc_a, loc_b = a[:, :4], b[:, :4]                                  # local anchors = text_part_tokens[:, 1:5]
    changed = [not torch.allclose(loc_a[:, j], loc_b[:, j], atol=1e-6) for j in range(4)]
    assert changed == [False, True, False, False], changed             # slot 2 is local column 1
    mb = _build(_args(npz, True, "anchors"), seed=0)
    c, d = _router_anchors(mb, inp), _router_anchors(mb, inp2)
    changed_b = [not torch.allclose(c[:, j], d[:, j], atol=1e-6) for j in range(4)]
    assert changed_b == [True, True, True, True], changed_b            # per-image centering mixes the other captions in


# ------------------------------------------------------------------ (4)
def test_per_slot_statistics_act_only_on_their_slot(tmp_path):
    npz, mu, U, S = _write_npz(tmp_path, "a", True, seed=0)
    mu2 = mu.copy(); mu2[3] += 0.5
    p2 = tmp_path / "b.npz"; np.savez(p2, mu=mu2, U=U, S=S)
    json.dump(json.load(open(npz + ".meta.json")), open(str(p2) + ".meta.json", "w"))
    m1, m2 = _build(_args(npz, True), seed=0), _build(_args(str(p2), True), seed=0)
    inp = _inputs(); o1, o2 = _forward(m1, inp, with_text=True), _forward(m2, inp, with_text=True)
    diff = [not torch.allclose(o1["text_part_tokens"][:, s], o2["text_part_tokens"][:, s]) for s in range(_M)]
    assert diff == [s == 3 for s in range(_M)], diff


# ------------------------------------------------------------------ (5)
def test_refusals(tmp_path):
    shared, *_ = _write_npz(tmp_path, "s", False)
    per, *_ = _write_npz(tmp_path, "p", True)
    with pytest.raises(ValueError, match="per-slot|shared"):
        _build(_args(shared, True), seed=0)
    with pytest.raises(ValueError, match="per-slot|shared"):
        _build(_args(per, False), seed=0)
    with pytest.raises(ValueError, match="requires --text_embed_transform partial_whiten"):
        _build(_model_args(per_slot_text_adapter=True, adapter_type="mlp", text_embed_transform="none", text_whiten_per_slot=True), seed=0)
    bad, *_ = _write_npz(tmp_path, "bad", True, M=_M - 1)
    with pytest.raises(ValueError, match="M ="):
        _build(_args(bad, True), seed=0)
    m = _build(_args(per, True), seed=0)
    with pytest.raises(RuntimeError, match="_whiten_slots"):
        m._whiten(torch.zeros(3, _D_PROJ))


# ------------------------------------------------------------------ (6)
@pytest.mark.parametrize("per_slot", [False, True])
def test_whitening_buffers_are_not_in_the_state_dict(tmp_path, per_slot):
    npz, *_ = _write_npz(tmp_path, "w", per_slot)
    sd = _build(_args(npz, per_slot), seed=0).state_dict()
    assert not any(k.startswith("text_whiten") for k in sd)


# ------------------------------------------------------------------ (2b) the foil / counterfactual pooled path uses the same transform
@pytest.mark.parametrize("per_slot", [False, True])
def test_pooled_loss_path_matches_the_forward(tmp_path, per_slot):
    npz, *_ = _write_npz(tmp_path, "w", per_slot)
    m = _build(_args(npz, per_slot), seed=0); inp = _inputs()
    out = _forward(m, inp, with_text=True)
    got = m._adapt_pooled_text_for_loss(inp["cached_text_part_raw"])
    assert torch.allclose(got, out["text_part_tokens"], atol=1e-6)
