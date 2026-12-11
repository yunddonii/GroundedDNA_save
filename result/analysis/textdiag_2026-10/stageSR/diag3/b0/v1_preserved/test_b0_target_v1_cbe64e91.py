"""Synthetic tests for b0_target.py (no checkpoint, cache, axis or code file is read)."""
import math
import os
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import b0_target as B  # noqa: E402

sys.path.insert(0, B.WT)
import loss_siglip2 as L  # noqa: E402


def fake_loss_self(tau_v=0.1, tau_t=0.07, thr=0.2, skip_global=True):
    return types.SimpleNamespace(text_code_kl_tau_v=tau_v, text_code_kl_tau_t=tau_t, text_code_kl_conf_threshold=thr,
                                 text_code_kl_skip_global=skip_global, text_code_kl_share=0.0)


def rand(*s, seed=0):
    return torch.randn(*s, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_target_matches_the_loss_function(seed):
    """KL(p_t || p_v) * conf, averaged like the loss, computed from b0's p_t / conf equals the loss's own value."""
    B_, M, K, D = 32, 5, 16, 24
    zv, zt, cb = rand(B_, M, D, seed=seed), 3 * rand(B_, M, D, seed=seed + 10), rand(M, K, D, seed=seed + 20)
    act = torch.ones(M, K, dtype=torch.bool)
    act[2, :3] = False
    ref = L.DNACodonHashLoss._loss_text_code_kl_per_codebook(fake_loss_self(), zv, zt, cb, codebook_active_mask=act)
    tgt, conf, conf_raw, pts = B.target_from_tokens(zt, cb, act, 0.07, 0.2, torch, F)
    zvn, cbn = F.normalize(zv, dim=-1), F.normalize(cb, dim=-1)
    losses = []
    for i, m in enumerate(range(1, M)):
        lv = zvn[:, m] @ cbn[m].T / 0.1
        lv = torch.where(act[m].unsqueeze(0), lv, torch.full_like(lv, -1e9))
        kl = F.kl_div(F.log_softmax(lv, -1), pts[i], reduction="none").sum(-1)
        c = conf[:, i].float()
        losses.append((kl * c).sum() / (c > 0).float().sum().clamp_min(1.0))
    assert torch.allclose(torch.stack(losses).mean(), ref, atol=1e-6)
    assert tgt.shape == (B_, M - 1) and bool((tgt[:, 1] >= 3).all())       # slot 2: inactive codewords never targeted


def test_conf_threshold_zeroes_low_confidence():
    zt = torch.zeros(4, 3, 8)
    zt[:, 1, 0] = 1.0                       # slot 1 aligned with codeword 0 -> confident
    cb = torch.eye(8)[:6].unsqueeze(0).repeat(3, 1, 1)
    tgt, conf, conf_raw, _ = B.target_from_tokens(zt, cb, None, 0.07, 0.2, torch, F)
    assert (tgt[:, 0] == 0).all() and (conf[:, 0] > 0.2).all()
    assert (conf[:, 1] == 0).all() and (conf_raw[:, 1] <= 0.2).all()      # slot 2 tokens are zero -> uniform -> dropped


def test_shape_mismatch_refused():
    with pytest.raises(B.B0Error):
        B.target_from_tokens(torch.zeros(2, 5, 8), torch.zeros(4, 6, 8), None, 0.07, 0.2, torch, F)


def test_codon_ids_from_continuous():
    cont = torch.zeros(2, 6, 4)
    cont[0, 0, 3] = cont[0, 1, 2] = cont[0, 2, 1] = 1        # slot 0 of row 0: 3,2,1 -> 16*3+4*2+1 = 57
    cont[0, 3, 0] = cont[0, 4, 0] = cont[0, 5, 1] = 1        # slot 1: 0,0,1 -> 1
    cont[1, :, 2] = 1                                         # all 2 -> 42
    ids = B.codon_ids_from_continuous(cont, 2, torch)
    assert ids.tolist() == [[57, 1], [42, 42]]


def test_keep_restricted():
    j = np.ones((2, 3), bool)
    r = B.keep_restricted(j, np.array([True, False]), np.array([True, True, False]))
    assert r.tolist() == [[True, True, False], [False, False, False]]


def _ok_args():
    return {k: v for k, v in B.EXPECT_ARGS.items() if v is not None}


def test_enabled_args_pass_and_absent_target_recorded():
    got = B.check_enabled_args(_ok_args())
    assert got["text_code_kl_target"] == "ABSENT"


def test_enabled_args_target_present_refused():
    a = dict(_ok_args(), text_code_kl_target="own_text")
    with pytest.raises(B.B0Error, match="text_code_kl_target"):
        B.check_enabled_args(a)


@pytest.mark.parametrize("key,val", [("text_embed_transform", "none"), ("disable_global_gate", "False"),
                                     ("text_codon_global_context", "image"), ("adapter_dropout", "0.1"),
                                     ("text_code_kl_share", "0.5"), ("per_slot_text_adapter", "False")])
def test_enabled_args_mismatch_refused(key, val):
    a = dict(_ok_args(), **{key: val})
    with pytest.raises(B.B0Error, match=key):
        B.check_enabled_args(a)


def test_enabled_args_missing_refused():
    a = _ok_args()
    del a["text_code_kl_tau_t"]
    with pytest.raises(B.B0Error, match="text_code_kl_tau_t"):
        B.check_enabled_args(a)


def fake_model(**over):
    q = types.SimpleNamespace(share_codebook=False, rigid_local=False, sphere_local=False)
    m = types.SimpleNamespace(quantizer=q, codebook_text_prompts=None, clip_text_suffix=None,
                              text_adapter=nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.0))]),
                              text_embed_transform="partial_whiten", _text_whiten_per_slot=True, mm_ema=False)
    for k, v in over.items():
        if k.startswith("q_"):
            setattr(q, k[2:], v)
        else:
            setattr(m, k, v)
    return m


def test_model_path_pass():
    assert all(B.check_model_path(fake_model(), nn).values())


@pytest.mark.parametrize("over", [{"codebook_text_prompts": torch.zeros(1)}, {"text_adapter": nn.Linear(4, 4)},
                                  {"clip_text_suffix": object()}, {"_text_whiten_per_slot": False},
                                  {"q_rigid_local": True}, {"mm_ema": True},
                                  {"text_adapter": nn.ModuleList([nn.Dropout(0.1)])},
                                  {"text_adapter": nn.ModuleList([nn.BatchNorm1d(4)])}])
def test_model_path_refused(over):
    with pytest.raises(B.B0Error):
        B.check_model_path(fake_model(**over), nn)


def test_state_hash_detects_buffer_change():
    m = nn.Linear(3, 2)
    m.register_buffer("ema", torch.zeros(3))
    h0 = B.state_hash(m)
    assert B.state_hash(m) == h0
    m.ema[1] = 1e-7
    assert B.state_hash(m) != h0


def test_text_stages_on_a_fake_model():
    """Stages T2-T5 call the model's own whitening / adapter / quantizer / codon path; checked on a stub."""
    M, P, D, K = 5, 6, 4, 8

    class Q:
        def get_effective_codebooks(self):
            return torch.eye(D).repeat(2, 1)[:K].unsqueeze(0).repeat(M, 1, 1)

        def get_effective_active_mask(self):
            return torch.ones(M, K, dtype=torch.bool)

    class Stub:
        quantizer = Q()
        text_adapter = nn.ModuleList([nn.Linear(P, D, bias=False) for _ in range(M)])

        def _whiten_slots(self, raw, start):
            return raw * 2.0

        def _encode_text_tokens_to_dna(self, toks, allow_mm_ema, deterministic_codon, local_global_context):
            assert allow_mm_ema is False and deterministic_codon is True and local_global_context is None
            cont = torch.zeros(toks.shape[0], M * 3, 4)
            cont[:, :, 1] = 1
            return {"codebook_indices": torch.zeros(toks.shape[0], M, dtype=torch.long), "continuous_code": cont}

    torch.manual_seed(0)
    out = B.text_stages(Stub(), torch.randn(3, M, P), torch, F, 0.07, 0.2)
    assert out["tokens"].shape == (3, M, D) and out["target"].shape == (3, M - 1)
    assert (out["codon"] == 21).all()                           # 16 + 4 + 1


def test_cli_refuses_existing_out(tmp_path, capsys, monkeypatch):
    # every real input path points nowhere, so even a run that skipped the exists-check could not read a real artifact
    monkeypatch.setattr(B, "PROD_SR", str(tmp_path / "no_sr"))
    monkeypatch.setattr(B, "E044", str(tmp_path / "no_ckpt"))
    monkeypatch.setattr(B, "WT", str(tmp_path / "no_tree"))
    p = tmp_path / "x.json"
    p.write_text("{}")
    with pytest.raises(B.B0Error, match="exists"):
        B.run(str(p))
    assert B.main(["--out", str(p)]) == 1
    assert "exists" in capsys.readouterr().err


def test_cli_maps_refusal_to_rc1(monkeypatch, capsys, tmp_path):
    def boom(out, threads=8):
        raise B.B0Error("synthetic refusal")
    monkeypatch.setattr(B, "run", boom)
    assert B.main(["--out", str(tmp_path / "y.json")]) == 1 and "synthetic refusal" in capsys.readouterr().err


def test_text_stages_refuses_nonfinite():
    class Q:
        def get_effective_codebooks(self):
            return torch.eye(4).repeat(2, 1).unsqueeze(0).repeat(5, 1, 1)

        def get_effective_active_mask(self):
            return torch.ones(5, 8, dtype=torch.bool)

    class Stub:
        quantizer = Q()
        text_adapter = nn.ModuleList([nn.Identity() for _ in range(5)])

        def _whiten_slots(self, raw, start):
            return raw

        def _encode_text_tokens_to_dna(self, toks, allow_mm_ema, deterministic_codon, local_global_context):
            cont = torch.full((toks.shape[0], 15, 4), float("nan"))
            return {"codebook_indices": torch.zeros(toks.shape[0], 5, dtype=torch.long), "continuous_code": cont}

    with pytest.raises(B.B0Error, match="non-finite"):
        B.text_stages(Stub(), torch.randn(2, 5, 4), torch, F, 0.07, 0.2)


# ------------------------------------------------------------------------------------------------ run-level checks (pure parts)
def test_ckpt_identity():
    B.check_ckpt_identity(B.CKPT_SHA, {"checkpoint_sha256": B.CKPT_SHA, "checkpoint_epoch_zero_based": 44})
    for got, rt in ((("0" * 64), {"checkpoint_sha256": B.CKPT_SHA, "checkpoint_epoch_zero_based": 44}),
                    (B.CKPT_SHA, {"checkpoint_sha256": "1" * 64, "checkpoint_epoch_zero_based": 44}),
                    (B.CKPT_SHA, {"checkpoint_sha256": B.CKPT_SHA, "checkpoint_epoch_zero_based": 39})):
        with pytest.raises(B.B0Error, match="checkpoint identity"):
            B.check_ckpt_identity(got, rt)


def test_check_aligned():
    B.check_aligned(["a", "b"], ["a", "b"], "x")
    with pytest.raises(B.B0Error, match="row alignment"):
        B.check_aligned(["a", "b"], ["b", "a"], "x")
    with pytest.raises(B.B0Error, match="row alignment"):
        B.check_aligned(["a"], ["a", "b"], "x")


def test_equivalence_verdict():
    B.equivalence_verdict(0.0, True)
    B.equivalence_verdict(B.TOL_EQ, True)
    with pytest.raises(B.B0Error, match="equivalence"):
        B.equivalence_verdict(2 * B.TOL_EQ, True)
    with pytest.raises(B.B0Error, match="equivalence"):
        B.equivalence_verdict(0.0, False)


def test_deterministic_and_state_invariant():
    a = {"x": torch.ones(2)}
    assert B.deterministic(a, {"x": torch.ones(2)}, torch)
    with pytest.raises(B.B0Error, match="deterministic"):
        B.deterministic(a, {"x": torch.tensor([1.0, 2.0])}, torch)
    with pytest.raises(B.B0Error, match="deterministic"):
        B.deterministic(a, {"y": torch.ones(2)}, torch)
    B.check_state_invariant("h", "h")
    with pytest.raises(B.B0Error, match="state changed"):
        B.check_state_invariant("h", "g")
