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


# ================================================================================================ v2 (audit §2 A-C)
import importlib.util as _ilu  # noqa: E402
import types as _types  # noqa: E402


def test_fix_parts_env_unset_and_wrong_inherited():
    env = {}
    assert B.fix_parts_env(env, {}) is None and env[B.PARTS_ENV] == "5"
    env = {B.PARTS_ENV: "6"}
    assert B.fix_parts_env(env, {"numpy": object()}) == "6" and env[B.PARTS_ENV] == "5"


@pytest.mark.parametrize("mod", ["model_siglip2", "dataloaders", "config", "loss_siglip2"])
def test_fix_parts_env_refuses_after_import(mod):
    env = {B.PARTS_ENV: "6"}
    with pytest.raises(B.B0Error, match="imported before"):
        B.fix_parts_env(env, {mod: object()})
    assert env[B.PARTS_ENV] == "6"


def test_check_effective_parts():
    assert B.check_effective_parts(5, 5, 5, 5)
    for args in ((6, 5, 5, 5), (5, 6, 5, 5), (5, 5, 6, 5), (5, 5, 5, -1)):
        with pytest.raises(B.B0Error, match="part counts"):
            B.check_effective_parts(*args)


def _eff_ok():
    out = {}
    for k, v in B.EXPECT_ARGS.items():
        if v is None:
            continue
        out[k] = True if v == "True" else False if v == "False" else (float(v) if v.replace(".", "", 1).isdigit() else v)
    return out


def test_effective_args_pass_with_parsed_types():
    got = B.check_effective_args(_eff_ok())
    assert got["grounded_text_routing"] is False and got["lambda_text_code_kl"] == 0.1


@pytest.mark.parametrize("key,val", [("grounded_text_routing", True), ("num_semantic_parts", 6), ("text_code_kl_tau_t", 0.05),
                                     ("disable_global_gate", False)])
def test_effective_args_mismatch_refused(key, val):
    e = dict(_eff_ok(), **{key: val})
    with pytest.raises(B.B0Error, match=key):
        B.check_effective_args(e)


def test_effective_args_missing_refused():
    e = _eff_ok()
    del e["grounded_text_routing"]
    with pytest.raises(B.B0Error, match="grounded_text_routing"):
        B.check_effective_args(e)


def test_raw_args_grounded_text_routing_refused():
    with pytest.raises(B.B0Error, match="grounded_text_routing"):
        B.check_enabled_args(dict(_ok_args(), grounded_text_routing="True"))


def test_model_grounded_text_routing_refused():
    with pytest.raises(B.B0Error, match="grounded_text_routing"):
        B.check_model_path(fake_model(grounded_text_routing=True), nn)


# ------------------------------------------------------------------------------------------------ v2 B: configuration binding
def _helper():
    spec = _ilu.spec_from_file_location("_t_args_txt_sign", B.SIGN_HELPER)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write_args(path, d):
    path.write_text("".join(f"{k:-<30s}{str(v):->70s}\n" for k, v in d.items()))


def _parse_raw(p):
    out = {}
    for line in open(p):
        k, _, rest = line.rstrip("\n").partition("-")
        v = rest.lstrip("-")
        out[k] = True if v == "True" else False if v == "False" else (float(v) if v.replace(".", "", 1).isdigit() else v)
    return out


def _layout(tmp_path, cfg, args=None, pt_bytes=None):
    run = tmp_path / "run"
    e = run / "epoch_ckpt" / "e044"
    e.mkdir(parents=True)
    a = dict(_eff_ok(), global_gate_init_logit=3.0) if args is None else args
    _write_args(e / "args.txt", a)
    cp = run / "config.pt"
    if pt_bytes is not None:
        cp.write_bytes(pt_bytes)
    elif cfg is not None:
        torch.save(cfg, cp)
    return str(e / "args.txt"), str(cp)


def _cfg():
    return dict(_eff_ok(), global_gate_init_logit=-3.0, extra_flag="x")


def _parse_full_with(helper):
    def f(p):
        d = _parse_raw(p)
        d.update(helper.repair(d, p))
        return _types.SimpleNamespace(**d)
    return f


def _decode(raw):
    import io as _io
    return torch.load(_io.BytesIO(raw), map_location="cpu", weights_only=False)


def test_bind_config_pass_records_sign_repair(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, _cfg())
    ns, rec = B.bind_config(ap, cp, h, _parse_full_with(h), _parse_raw, _decode)
    assert ns.global_gate_init_logit == -3.0 and "global_gate_init_logit" in rec["sign_repairs"]
    assert rec["negative_values"] == {"global_gate_init_logit": -3.0} and rec["config_sha256"] == hashlib_sha(cp)
    assert "grounded_text_routing" in rec["path_keys_checked_against_config"] and rec["text_code_kl_target_in_config"] is False


def hashlib_sha(p):
    import hashlib as _h
    return _h.sha256(open(p, "rb").read()).hexdigest()


def test_bind_config_missing_config_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, None)
    with pytest.raises(B.B0Error, match="config.pt missing"):
        B.bind_config(ap, cp, h, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_unreadable_config_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, None, pt_bytes=b"not a pickle")
    with pytest.raises(B.B0Error, match="could not be decoded"):
        B.bind_config(ap, cp, h, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_helper_selects_other_config_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, _cfg())
    other = tmp_path / "other_config.pt"
    torch.save(_cfg(), other)
    with pytest.raises(B.B0Error, match="selects"):
        B.bind_config(ap, str(other), h, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_effective_vs_config_mismatch_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, dict(_cfg(), text_code_kl_tau_t=0.05))
    with pytest.raises(B.B0Error, match="differ from config.pt"):
        B.bind_config(ap, cp, h, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_extra_key_mismatch_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, dict(_cfg(), codebook_size=32), args=dict(_eff_ok(), global_gate_init_logit=3.0, codebook_size=64))
    with pytest.raises(B.B0Error, match="codebook_size"):
        B.bind_config(ap, cp, h, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_changed_during_parse_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, _cfg())
    pf = _parse_full_with(h)

    def parse_and_touch(p):
        ns = pf(p)
        torch.save(dict(_cfg(), extra_flag="y"), cp)
        return ns
    with pytest.raises(B.B0Error, match="changed while"):
        B.bind_config(ap, cp, h, parse_and_touch, _parse_raw, _decode)


def test_bind_config_helper_negatives_disagree_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, _cfg())
    fake = _types.SimpleNamespace(find_config_pt=h.find_config_pt, negative_values=lambda p: {})
    with pytest.raises(B.B0Error, match="negative values differ"):
        B.bind_config(ap, cp, fake, _parse_full_with(h), _parse_raw, _decode)


def test_bind_config_helper_cannot_read_refused(tmp_path):
    h = _helper()
    ap, cp = _layout(tmp_path, _cfg())
    fake = _types.SimpleNamespace(find_config_pt=h.find_config_pt, negative_values=lambda p: None)
    with pytest.raises(B.B0Error, match="could not read"):
        B.bind_config(ap, cp, fake, _parse_full_with(h), _parse_raw, _decode)


# ------------------------------------------------------------------------------------------------ v2: hand-calculated score fixture
def _pair_block():
    sys.path.insert(0, B.PROD_SR)
    sys.path.insert(0, os.path.join(B.PROD_SR, "diag"))
    import diag_d1d2 as DG
    return DG.pair_block


def test_score_from_hand_calculated():
    """2 queries x 3 gallery, slot 1 only differs between codes; pair (0, 2) is unknown (not judged)."""
    tq = np.array([[5, 0, 0, 0], [7, 0, 0, 0]])
    tg = np.array([[5, 0, 0, 0], [5, 0, 0, 0], [7, 0, 0, 0]])
    img_q = np.array([[1, 0, 0, 0], [1, 0, 0, 0]])
    img_g = np.array([[1, 0, 0, 0], [2, 0, 0, 0], [1, 0, 0, 0]])
    share = np.array([[True, False, False], [False, True, True]])
    judged = np.array([[True, True, False], [True, True, True]])
    keep = (np.array([[True] * 4, [False] * 4]), np.ones((3, 4), bool))
    out, cov = B.score_from({"O": (share, judged)}, {"target_codeword": (tq, tg), "image_final_codon_BIOG": (img_q, img_g)},
                            keep, _pair_block())
    full = out["O"]["slot1"]["full"]["target_codeword"]
    # equal&judged: (0,0) share, (0,1) not, (1,2) share -> precision 2/3; share&judged: (0,0) eq, (1,1) no, (1,2) eq -> E1 2/3;
    # judged & not share: (0,1) eq, (1,0) no -> U1 1/2
    assert math.isclose(full["precision"], 2 / 3) and math.isclose(full["E1"], 2 / 3) and math.isclose(full["U1"], 0.5)
    assert full["E1_support"] == 3 and full["U1_support"] == 2
    kept = out["O"]["slot1"]["conf_kept"]["target_codeword"]          # only query 0 kept: pairs (0,0) share eq, (0,1) eq
    assert kept["E1"] == 1.0 and kept["U1"] == 1.0 and math.isclose(kept["precision"], 0.5) and kept["E1_support"] == 1
    img_kept = out["O"]["slot1"]["conf_kept"]["image_final_codon_BIOG"]   # same matched pairs: (0,0) eq share, (0,1) not eq
    assert img_kept["E1"] == 1.0 and img_kept["U1"] == 0.0 and img_kept["U1_support"] == 1
    assert cov["slot1"]["O"] == {"judged_pairs": 5, "judged_pairs_both_kept": 2, "pair_coverage": 0.4}
    assert set(out["O"]) == {"slot1", "slot2", "slot3", "slot4"}
