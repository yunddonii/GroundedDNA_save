"""(2026-11-13, stage V7 U2) rigid text-anchored local codebooks (--u2_local_codebook_npz) and the W-free text_code_kl target
(--text_code_kl_target caption_centroid).

CPU only. The real parser, SemanticCodebookQuantizer, SigLIP2SemanticOTModel (fake CLIP shell, cached path), DNACodonHashLoss and
trainer validator; synthetic centroids written to a temporary npz. Pinned (the supervision's integration bundle):
  (1) parser defaults / closed choices; validator truth table; main() calls it after the DW validator;
  (2) default off: no rigid state, no u2 outputs, get_effective_codebooks() is the buffer itself, the target helper is inert;
  (3) every consumer reads one effective codebook: bank 0 = EMA buffer, banks 1..4 = E_m Q_m^T with orthonormal Q columns, pairwise
      distances / angles equal to the centroids'; the model output 'codebooks' is that tensor;
  (4) building the rigid banks does not move the global RNG stream (every other tensor equals the default model's);
  (5) a caption-routed training forward EMA-writes bank 0 only; revival touches bank 0 only; codebook-rewriting helpers refuse;
  (6) gradient contract through the REAL code: VQ, text_code_kl, bu reach Q; the STE path and xmodal_commit do not; E has no gradient;
  (7) the caption_centroid target equals the hand formula, does not depend on any trainable module, zero weight for rows without a
      caption, refuses outputs without the u2 keys;
  (8) Q is in the trainer's parameter group; an Adam step keeps the geometry; state_dict reload reproduces codebooks and codes;
  (9) provenance: u2_meta sha256 = the file's.
"""
from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from model_siglip2 import NUM_SEMANTIC_PARTS, SemanticCodebookQuantizer
from train_siglip2 import _validate_u2_args

from tests.test_train_routing_mode import _B, _D_PROJ, _build, _forward, _inputs, _model_args  # noqa: E402

M, K, P = NUM_SEMANTIC_PARTS, 4, _D_PROJ                                         # M = slots in this test env (5 in real runs)
ZERO_DEFAULTS = ["--lambda_codon_text_anchor", "0", "--lambda_hash", "0", "--lambda_hash_hard", "0", "--lambda_recon", "0",
                 "--lambda_ntxent", "0", "--lambda_vq", "0", "--lambda_quant", "0", "--lambda_anchor", "0", "--lambda_dna", "0",
                 "--lambda_bu", "0"]


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _npz(tmp_path, seed=0):
    g = torch.Generator().manual_seed(seed)
    E = F.normalize(torch.randn(M - 1, K, P, generator=g), dim=-1)
    tm = torch.randn(M - 1, P, generator=g)
    p = tmp_path / f"u2_{seed}.npz"
    np.savez(p, E=E.numpy(), tmean=tm.numpy())
    return str(p), E, tm


def _model(tmp_path=None, seed=0, **kw):
    a = dict(codebook_update="ema", adapter_dropout=0.0); a.update(kw)
    if tmp_path is not None:
        a["u2_local_codebook_npz"] = _npz(tmp_path)[0]
    return _build(_model_args(**a), seed=seed)


def _qparams(model):
    return [p for n, p in model.named_parameters() if n.startswith("quantizer.rigid_maps.")]


def _Wcols(model, m):
    return model.quantizer.rigid_maps[m].weight                                       # [D, P]


# ------------------------------------------------------------------ (1)
def test_parser_defaults_and_choices():
    a = _args()
    assert a.u2_local_codebook_npz is None and a.u2_q_seed == 2026
    assert a.text_code_kl_target == "own_text" and a.text_code_kl_target_tau is None
    with pytest.raises(SystemExit):
        _args("--text_code_kl_target", "own_caption")


def test_validator_truth_table(tmp_path):
    path = _npz(tmp_path)[0]
    _validate_u2_args(_args())
    _validate_u2_args(_args("--u2_local_codebook_npz", path))
    _validate_u2_args(_args("--u2_local_codebook_npz", path, "--text_code_kl_target", "caption_centroid",
                            "--lambda_text_code_kl", "0.1", "--text_code_kl_skip_global"))
    bad = [
        (["--text_code_kl_target", "caption_centroid"], "needs --u2_local_codebook_npz"),
        (["--u2_local_codebook_npz", str(tmp_path / "missing.npz")], "is not a file"),
        (["--u2_local_codebook_npz", path, "--codebook_update", "gradient"], "codebook_update"),
        (["--u2_local_codebook_npz", path, "--share_codebook"], "share_codebook"),
        (["--u2_local_codebook_npz", path, "--codebook_K_max", "9999"], "codebook_K_max"),
        (["--u2_local_codebook_npz", path, "--codebook_repel_strength", "0.1"], "repel"),
        (["--u2_local_codebook_npz", path, "--text_init_codebook", "kmeans"], "text_init_codebook"),
        (["--u2_local_codebook_npz", path, "--ema_writer", "notext"], "ema_writer"),
        (["--u2_local_codebook_npz", path, "--concept_codebook_npz", path], "concept_codebook_npz"),
        (["--u2_local_codebook_npz", path, "--text_code_kl_target", "caption_centroid", "--text_code_kl_skip_global"], "lambda_text_code_kl"),
        (["--u2_local_codebook_npz", path, "--text_code_kl_target", "caption_centroid", "--lambda_text_code_kl", "0.1"], "skip_global"),
        (["--u2_local_codebook_npz", path, "--text_code_kl_target", "caption_centroid", "--lambda_text_code_kl", "0.1",
          "--text_code_kl_skip_global", "--text_code_kl_share", "0.5"], "text_code_kl_share"),
        (["--u2_local_codebook_npz", path, "--text_code_kl_target", "caption_centroid", "--lambda_text_code_kl", "0.1",
          "--text_code_kl_skip_global", "--text_code_kl_path", "notext"], "text_code_kl_path"),
    ]
    for argv, needle in bad:
        with pytest.raises(ValueError, match=needle):
            _validate_u2_args(_args(*argv))


def test_main_calls_the_validator_after_the_dw_validator():
    src = inspect.getsource(train_siglip2.main)
    assert "_validate_u2_args(args)" in src
    assert src.index("_validate_ema_writer_args(args)") < src.index("_validate_u2_args(args)") < src.index("SigLIP2SemanticOTModel(")


# ------------------------------------------------------------------ (2)
def test_default_off_is_inert():
    m = _model()
    q = m.quantizer
    assert q.rigid_local is False and not hasattr(q, "rigid_maps") and m.u2_meta is None
    assert q.get_effective_codebooks() is q.codebooks
    out = _forward(m, _inputs(), with_text=True)
    assert not any(k.startswith("u2_") for k in out)
    crit = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos"))
    assert crit._u2_fixed_target(out) == {}


# ------------------------------------------------------------------ (3)
def test_effective_codebooks_and_rigid_geometry(tmp_path):
    path, E, _ = _npz(tmp_path)
    m = _build(_model_args(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path), seed=0)
    q = m.quantizer
    eff = q.get_effective_codebooks()
    assert eff.shape == q.codebooks.shape
    assert torch.equal(eff[0], q.codebooks[0])
    for b in range(M - 1):
        W = _Wcols(m, b)
        assert torch.allclose(W.T @ W, torch.eye(P), atol=1e-5)                       # orthonormal columns
        assert torch.allclose(eff[b + 1], E[b] @ W.T, atol=1e-6)
        assert torch.allclose(torch.cdist(eff[b + 1], eff[b + 1]), torch.cdist(E[b], E[b]), atol=1e-5)
        assert torch.allclose(eff[b + 1].norm(dim=-1), torch.ones(K), atol=1e-5)
    assert not q.rigid_E.requires_grad and all(p is not q.rigid_E for p in m.parameters())
    out = _forward(m, _inputs(), with_text=True)                                      # training: bank 0 is EMA-written after the lookup
    assert torch.allclose(out["codebooks"][1:], eff[1:], atol=1e-6)
    m.eval(); eff_e = q.get_effective_codebooks()
    out_e = _forward(m, _inputs(), with_text=False)
    assert torch.allclose(out_e["codebooks"], eff_e, atol=1e-6)                       # one effective tensor reaches the loss
    d = ((out_e["semantic_visual_tokens"].unsqueeze(2) - eff_e.detach().unsqueeze(0)) ** 2).sum(-1)
    assert torch.equal(out_e["codebook_indices"], d.argmin(-1))                       # lookup reads the effective codebook


# ------------------------------------------------------------------ (4)
def test_rigid_banks_do_not_move_the_global_rng_stream(tmp_path):
    base = _model(seed=3).state_dict()
    u2 = _model(tmp_path, seed=3).state_dict()
    extra = [k for k in u2 if k not in base]
    assert extra and all(k.startswith("quantizer.rigid_") or k == "u2_tmean" for k in extra)
    for k, v in base.items():
        assert torch.equal(v, u2[k]), k


def _record_accelerator_seeding(monkeypatch):
    """Replace every accelerator seeding entry torch.manual_seed reaches (installed torch 2.6: cuda.manual_seed_all, mps.manual_seed,
    xpu.manual_seed_all) and cuda.manual_seed by recorders; nothing is seeded for real."""
    calls = []
    for mod, name in ((torch.cuda, "manual_seed_all"), (torch.cuda, "manual_seed"), (torch.mps, "manual_seed"), (torch.xpu, "manual_seed_all")):
        monkeypatch.setattr(mod, name, lambda *a, _n=f"{mod.__name__}.{name}", **k: calls.append((_n, a)))
    return calls


def test_rigid_init_touches_no_accelerator_rng_and_restores_cpu(monkeypatch):
    """(2026-11-13 audit fix) the Q draw must not seed any accelerator RNG; the CPU stream is restored; Q is the CPU-seeded draw."""
    calls = _record_accelerator_seeding(monkeypatch)
    E = F.normalize(torch.randn(M - 1, K, P), dim=-1)
    torch.manual_seed(11); calls.clear()                                            # positive control: the recorder sees torch.manual_seed
    torch.manual_seed(11); assert calls and calls[0][0] == "torch.cuda.manual_seed_all"
    calls.clear(); before = torch.get_rng_state()
    q = SemanticCodebookQuantizer(num_codebooks=M, codebook_size=K, d_model=6, update_mode="ema")
    torch.set_rng_state(before); q.enable_rigid_local(E, seed=2026)
    assert calls == [], calls
    assert torch.equal(torch.get_rng_state(), before)
    ref = []                                                                         # the pre-fix draw (torch.manual_seed, accelerators recorded only)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        for _ in range(M - 1):
            lin = torch.nn.Linear(P, 6, bias=False); torch.nn.init.orthogonal_(lin.weight)
            ref.append(torch.nn.utils.parametrizations.orthogonal(lin).weight.detach().clone())
    for m in range(M - 1):
        assert torch.equal(q.rigid_maps[m].weight.detach(), ref[m]), m                # same Q as before the fix: only accelerator seeding removed


def test_model_build_with_u2_seeds_no_accelerator_rng_with_the_q_seed(tmp_path, monkeypatch):
    calls = _record_accelerator_seeding(monkeypatch)
    _model(tmp_path, seed=3)
    assert [c for c in calls if c[1] and int(c[1][0]) == 2026] == [], calls          # the helper's own torch.manual_seed(3) is allowed
    assert calls and all(int(c[1][0]) == 3 for c in calls), calls                   # positive control: the recorder was live during the build


# ------------------------------------------------------------------ (5)
def test_training_forward_writes_bank0_only(tmp_path):
    m = _model(tmp_path)
    q = m.quantizer
    names = ("codebooks", "cluster_size", "embed_avg", "embed_sqavg")
    before = {n: getattr(q, n).clone() for n in names}
    W_before = [_Wcols(m, b).detach().clone() for b in range(M - 1)]
    _forward(m, _inputs(), with_text=True)
    assert not torch.equal(q.codebooks[0], before["codebooks"][0])                   # bank 0 written (positive control)
    for n in names:
        assert torch.equal(getattr(q, n)[1:], before[n][1:]), n                       # rows 1..4 never written
    for b in range(M - 1):
        assert torch.equal(_Wcols(m, b), W_before[b])                                 # no optimiser step, maps unchanged


def test_revival_touches_bank0_only(tmp_path):
    m = _model(tmp_path)
    q = m.quantizer
    with torch.no_grad():
        q.cluster_size.fill_(10.0); q.cluster_size[:, 0] = 1e-6                       # codeword 0 dead in every bank
    before = {n: getattr(q, n).clone() for n in ("codebooks", "cluster_size", "embed_avg", "embed_sqavg")}
    n = q._revive_dead_codes(torch.randn(6, M, q.d_model))
    assert n == 1                                                                     # bank 0 only
    assert not torch.equal(q.codebooks[0, 0], before["codebooks"][0, 0])
    for k, v in before.items():
        assert torch.equal(getattr(q, k)[1:], v[1:]), k


def test_quantizer_refusals():
    E = F.normalize(torch.randn(M - 1, K, P), dim=-1)
    for kw, needle in ((dict(update_mode="gradient"), "codebook_update ema"), (dict(update_mode="ema", share_codebook=True), "share_codebook"),
                       (dict(update_mode="ema", K_max=K + 2), "K_max"), (dict(update_mode="ema", repel_strength=0.1), "repulsion")):
        q = SemanticCodebookQuantizer(num_codebooks=M, codebook_size=K, d_model=6, **kw)
        with pytest.raises(ValueError, match=needle):
            q.enable_rigid_local(E)
    q = SemanticCodebookQuantizer(num_codebooks=M, codebook_size=K, d_model=3, update_mode="ema")
    with pytest.raises(ValueError, match="must not exceed d_model"):
        q.enable_rigid_local(E)
    q = SemanticCodebookQuantizer(num_codebooks=M, codebook_size=K, d_model=6, update_mode="ema"); q.enable_rigid_local(E)
    for call in (lambda: q.initialize_from_text_anchors(torch.randn(8, M, 6)), lambda: q.warm_start_from_state(q.codebooks, q.cluster_size, q.embed_avg, K),
                 lambda: q.do_split(1, torch.randn(4, M, 6)), lambda: q._codeword_repulsion()):
        with pytest.raises(RuntimeError, match="U2"):
            call()
    q.train(); q._ema_local_input = torch.randn(4, M - 1, 6)
    with pytest.raises(RuntimeError, match="U2"):
        q(torch.randn(4, M, 6))


# ------------------------------------------------------------------ (6) gradient contract through the real code
def _grads_of(model, loss):
    for p in model.parameters():
        p.grad = None
    loss.backward()
    gq = sum(float(p.grad.abs().sum()) for p in _qparams(model) if p.grad is not None)
    gv = sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.startswith("visual_adapter.") and p.grad is not None)
    return gq, gv


@pytest.mark.parametrize("flag, reaches_q", [
    ("--lambda_vq", True), ("--lambda_text_code_kl", True), ("--lambda_bu", True),
    ("--lambda_xmodal_commit", False), ("--lambda_text_hash_ntxent", False), ("--lambda_dna", False),
])
def test_gradient_contract_single_term_through_the_criterion(tmp_path, flag, reaches_q):
    m = _model(tmp_path)                                                              # model computes every path (default test lambdas)
    out = _forward(m, _inputs(), with_text=True)
    crit = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *ZERO_DEFAULTS, "--lambda_text_hash_ntxent", "0",
                                  "--lambda_xmodal_commit", "0", "--text_code_kl_skip_global", flag, "0.5"))
    total = crit(outputs=out, epoch=0)["loss"]
    assert float(total) > 0.0 and torch.isfinite(total)
    gq, gv = _grads_of(m, total)
    assert (gq > 0.0) == reaches_q, (flag, gq)
    assert gv > 0.0 or flag == "--lambda_vq"                                          # the term itself is live upstream


def test_ste_quantized_tokens_give_q_exactly_zero(tmp_path):
    m = _model(tmp_path)
    out = _forward(m, _inputs(), with_text=True)
    gq, gv = _grads_of(m, out["quantized_tokens"].pow(2).sum())
    assert gq == 0.0 and gv > 0.0
    out2 = _forward(m, _inputs(), with_text=True)
    gq2, _ = _grads_of(m, out2["quantized_tokens_raw"].pow(2).sum())                  # positive control: the raw codewords do
    assert gq2 > 0.0


# ------------------------------------------------------------------ (7) caption_centroid target
def _crit_t(*argv):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", "--lambda_text_code_kl", "0.1", "--text_code_kl_skip_global",
                                  "--text_code_kl_target", "caption_centroid", *argv))


def test_target_equals_hand_formula_and_ignores_trainable_modules(tmp_path):
    path, E, tm = _npz(tmp_path)
    m = _build(_model_args(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path), seed=0)
    inp = _inputs()
    out = _forward(m, inp, with_text=True)
    crit = _crit_t()
    tg = crit._u2_fixed_target(out)
    cap = inp["cached_text_part_raw"][:, 1:M]
    hand = F.softmax(torch.einsum("bmp,mkp->bmk", F.normalize(cap - tm.unsqueeze(0), dim=-1), E) / crit.text_code_kl_tau_t, dim=-1)
    assert torch.allclose(tg["fixed_target"], hand, atol=1e-6) and not tg["fixed_target"].requires_grad
    with torch.no_grad():                                                             # move every trainable text-side module
        for n, p in m.named_parameters():
            if n.startswith(("text_adapter", "rigid", "quantizer.rigid_maps")):
                p.add_(0.5)
    out2 = _forward(m, inp, with_text=True)
    assert torch.equal(crit._u2_fixed_target(out2)["fixed_target"], tg["fixed_target"])
    tau = _crit_t("--text_code_kl_target_tau", "0.3")._u2_fixed_target(out)["fixed_target"]
    assert not torch.allclose(tau, tg["fixed_target"])


def test_rows_without_caption_get_zero_weight_and_missing_outputs_refuse(tmp_path):
    m = _model(tmp_path)
    out = _forward(m, _inputs(), with_text=True)
    crit = _crit_t("--text_code_kl_conf_threshold", "0.0")
    tg = crit._u2_fixed_target(out)
    z, t, cb = out["semantic_visual_tokens"], out["text_part_tokens"], out["codebooks"]
    full = crit._loss_text_code_kl_per_codebook(z, t, cb, **tg)
    mask = tg["fixed_mask"].clone(); mask[0] = False
    part = crit._loss_text_code_kl_per_codebook(z, t, cb, fixed_target=tg["fixed_target"], fixed_mask=mask)
    none = crit._loss_text_code_kl_per_codebook(z, t, cb, fixed_target=tg["fixed_target"], fixed_mask=torch.zeros_like(mask))
    assert float(none) == 0.0 and float(part) < float(full)
    # hand: row 0 removed from the weighted sum, mean over B (threshold 0)
    zn, cn = F.normalize(z, dim=-1), F.normalize(cb, dim=-1); tot = []
    for s in range(1, M):
        pt = tg["fixed_target"][:, s - 1]
        conf = (1 - (-(pt * pt.clamp_min(1e-8).log()).sum(-1)) / np.log(K)).clamp(0, 1); conf[0] = 0.0
        kl = F.kl_div(F.log_softmax(zn[:, s] @ cn[s].T / crit.text_code_kl_tau_v, -1), pt, reduction="none").sum(-1)
        tot.append((kl * conf).mean())
    assert torch.allclose(part, torch.stack(tot).mean(), atol=1e-6)
    m0 = _model()
    with pytest.raises(ValueError, match="u2_E"):
        crit._u2_fixed_target(_forward(m0, _inputs(), with_text=True))


# ------------------------------------------------------------------ (8)
def test_q_in_trainer_group_adam_keeps_geometry_and_reload_reproduces(tmp_path):
    path, E, _ = _npz(tmp_path)
    a = _model_args(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path)
    m = _build(a, seed=0)
    other = [n for n, p in m.named_parameters() if p.requires_grad and not n.startswith("backbone.")]   # the trainer's group rule
    assert any(n.startswith("quantizer.rigid_maps.") and n.endswith("original") for n in other)
    opt = torch.optim.Adam(_qparams(m), lr=0.05)
    crit = DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *ZERO_DEFAULTS, "--lambda_vq", "0.5"))
    for _ in range(5):
        out = _forward(m, _inputs(), with_text=True)
        opt.zero_grad(); crit(outputs=out, epoch=0)["loss"].backward(); opt.step()
    eff = m.quantizer.get_effective_codebooks().detach()
    for b in range(M - 1):
        W = _Wcols(m, b)
        assert torch.allclose(W.T @ W, torch.eye(P), atol=1e-5)
        assert torch.allclose(torch.cdist(eff[b + 1], eff[b + 1]), torch.cdist(E[b], E[b]), atol=1e-4)
    m.eval(); sd = m.state_dict()
    m2 = _build(a, seed=11); m2.load_state_dict(sd, strict=True); m2.eval()
    assert torch.allclose(m2.quantizer.get_effective_codebooks(), m.quantizer.get_effective_codebooks(), atol=1e-6)
    o1, o2 = _forward(m, _inputs(5), with_text=False), _forward(m2, _inputs(5), with_text=False)
    assert torch.equal(o1["codebook_indices"], o2["codebook_indices"])


# ------------------------------------------------------------------ (9)
def test_provenance_sha(tmp_path):
    path, _, _ = _npz(tmp_path)
    m = _build(_model_args(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path), seed=0)
    assert m.u2_meta["sha256"] == hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert m.u2_meta["E_shape"] == [M - 1, K, P] and m.u2_meta["q_seed"] == 2026


# ================================================================== (10) U2S: spherical local quantisation (2026-11-14)
def _pair(tmp_path, **kw):
    """The same weights with and without the sphere (same seed, same npz; the sphere adds no parameter and no RNG draw)."""
    path = _npz(tmp_path)[0]
    base = dict(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path); base.update(kw)
    return _build(_model_args(**base), seed=0), _build(_model_args(**base, u2_sphere_local=True), seed=0)


def _cos(a, b):
    return F.cosine_similarity(a, b, dim=-1)


def _crit_s(*argv, sphere=True):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *ZERO_DEFAULTS, "--lambda_text_hash_ntxent", "0",
                                  "--lambda_xmodal_commit", "0", "--lambda_text_code_kl", "0", "--text_code_kl_skip_global",
                                  *(["--u2_sphere_local"] if sphere else []), *argv))


def test_u2s_parser_default_and_validator(tmp_path):
    path = _npz(tmp_path)[0]
    assert _args().u2_sphere_local is False
    _validate_u2_args(_args("--u2_local_codebook_npz", path, "--u2_sphere_local"))
    with pytest.raises(ValueError, match="needs --u2_local_codebook_npz"):
        _validate_u2_args(_args("--u2_sphere_local"))
    for name, value, needle in [
        ("vq_distance_mode", "cosine", "vq_distance_mode"), ("vq_loss_cosine", True, "vq_loss_cosine"),
        ("local_residual_quant", True, "local_residual_quant"), ("routed_cls_add_gamma", 0.1, "routed_cls_add_gamma"),
        ("text_inject_train_only", "add", "text_inject_train_only"), ("pq_slot_subspace", True, "pq_slot_subspace"),
        ("quant_center_local", True, "quant_center_local"), ("codon_input_source", "routed", "codon_input_source"),
        ("codon_residual_gamma", 0.1, "codon_residual_gamma"), ("codon_text_anchor", True, "codon_text_anchor"),
        ("mm_ema", True, "mm_ema"), ("lambda_cw_xmodal", 0.1, "lambda_cw_xmodal"),
    ]:
        a = _args("--u2_local_codebook_npz", path, "--u2_sphere_local")
        assert hasattr(a, name), name                                                # the option exists under this name
        setattr(a, name, value)
        with pytest.raises(ValueError, match=needle):
            _validate_u2_args(a)
        b = _args("--u2_local_codebook_npz", path); setattr(b, name, value)          # the same option without the sphere is not refused here
        _validate_u2_args(b)


def test_u2s_model_and_quantizer_refusals(tmp_path):
    with pytest.raises(ValueError, match="needs --u2_local_codebook_npz"):
        _build(_model_args(codebook_update="ema", u2_sphere_local=True), seed=0)
    plain = _model()                                                                  # no rigid banks
    with pytest.raises(ValueError, match="rigid local banks"):
        plain.quantizer.enable_sphere_local()
    rigid = _model(tmp_path)                                                          # rigid, sphere off
    assert rigid.quantizer.sphere_local is False and rigid.quantizer.rigid_scale == 1.0
    with pytest.raises(RuntimeError, match="without enable_sphere_local"):
        rigid.quantizer.project_local_to_sphere(torch.randn(2, M, rigid.quantizer.d_model))


def test_u2s_geometry_same_hard_indices_and_raw_tokens_kept(tmp_path):
    m0, m1 = _pair(tmp_path)
    s = float(m1.quantizer.d_model) ** 0.5
    assert m1.quantizer.sphere_local and abs(m1.quantizer.rigid_scale - s) < 1e-12
    assert sorted(m0.state_dict().keys()) == sorted(m1.state_dict().keys())            # no new state
    c0, c1 = m0.quantizer.get_effective_codebooks(), m1.quantizer.get_effective_codebooks()
    assert torch.equal(c0[0], c1[0])                                                   # bank 0 identical
    assert torch.allclose(c1[1:], s * c0[1:], atol=1e-5)                               # local banks = s * E Q^T
    assert torch.allclose(c1[1:].norm(dim=-1), torch.full((M - 1, K), s), atol=1e-4)
    o0, o1 = _forward(m0, _inputs(), with_text=True), _forward(m1, _inputs(), with_text=True)
    z0, z1 = o0["semantic_visual_tokens"], o1["semantic_visual_tokens"]
    assert torch.allclose(z0, z1, atol=1e-5)                                           # the raw image token is not overwritten
    assert torch.allclose(o0["text_part_tokens"], o1["text_part_tokens"], atol=1e-5)   # nor the raw text token
    assert torch.equal(o0["codebook_indices"], o1["codebook_indices"])                 # lookup: same hard index at fixed weights
    assert torch.equal(o0["text_codebook_indices"], o1["text_codebook_indices"]) if "text_codebook_indices" in o0 else True
    u, ut = o1["quantizer_input"], o1["codeword_text_tokens"]
    assert torch.equal(u[:, 0], z1[:, 0])                                              # slot 0 exactly as given
    assert torch.equal(ut[:, 0], o1["text_part_tokens"][:, 0])
    assert torch.allclose(u[:, 1:].norm(dim=-1), torch.full((_B, M - 1), s), atol=1e-4)
    assert torch.allclose(ut[:, 1:].norm(dim=-1), torch.full((_B, M - 1), s), atol=1e-4)
    assert torch.allclose(_cos(u[:, 1:], z1[:, 1:]), torch.ones(_B, M - 1), atol=1e-5)   # direction kept
    assert not torch.allclose(z1[:, 1:].norm(dim=-1), torch.full((_B, M - 1), s), atol=1e-2)   # the raw token is not on the sphere
    assert torch.equal(o0["quantizer_input"], o0["semantic_visual_tokens"])            # sphere off: input = raw token
    D = m1.quantizer.d_model                                                           # distances = 2 D (1 - cos), bounded
    cosk = torch.einsum("bmd,mkd->bmk", F.normalize(z1[:, 1:], dim=-1), F.normalize(c1[1:], dim=-1))
    assert torch.allclose(o1["codebook_distances"][:, 1:], 2 * D * (1 - cosk), atol=1e-3)
    assert float(o1["codebook_distances"][:, 1:].max()) <= 4 * D + 1e-3
    assert torch.allclose(o1["quantized_tokens"][:, 1:].norm(dim=-1), torch.full((_B, M - 1), s), atol=1e-4)   # head input scale
    d = _forward(m1, _inputs(), with_text=False)                                       # deployment: same projection, no caption
    assert torch.allclose(d["quantizer_input"][:, 1:].norm(dim=-1), torch.full((_B, M - 1), s), atol=1e-4)
    assert torch.equal(d["quantizer_input"][:, 0], d["semantic_visual_tokens"][:, 0])


def test_u2s_each_quantiser_call_consumes_the_exported_input(tmp_path):
    _, m1 = _pair(tmp_path)
    s = float(m1.quantizer.d_model) ** 0.5
    seen, orig = [], m1.quantizer.forward
    def spy(x):
        seen.append(x); return orig(x)
    m1.quantizer.forward = spy
    try:
        o = _forward(m1, _inputs(), with_text=True)
    finally:
        del m1.quantizer.forward
    assert any(x is o["quantizer_input"] for x in seen)                                # image call: exactly the exported tensor
    assert any(x is o["codeword_text_tokens"] for x in seen)                           # text call: exactly the exported tensor
    for x in seen:                                                                     # no call ever sees a raw local token
        assert torch.allclose(x[:, 1:].norm(dim=-1), torch.full_like(x[:, 1:, 0], s), atol=1e-4)


def test_u2s_criterion_vq_reads_the_consumed_input(tmp_path):
    m0, m1 = _pair(tmp_path)
    o = _forward(m1, _inputs(), with_text=True); o["semantic_visual_tokens"].retain_grad()
    crit = _crit_s("--lambda_vq", "0.5")
    res = crit(outputs=o, epoch=0)
    z, u, q = o["semantic_visual_tokens"], o["quantizer_input"], o["quantized_tokens_raw"]
    D = z.shape[-1]
    per = torch.cat([((z[:, :1] - q[:, :1]) ** 2).sum(-1) / D, 2 * (1 - _cos(z[:, 1:], q[:, 1:]))], dim=1)   # slot 0 raw MSE; local 2(1-cos)
    want = (1.0 + crit.beta_vq) * per.mean()
    assert torch.allclose(res["loss_vq"], want, atol=1e-5), (float(res["loss_vq"]), float(want))
    assert float(per[:, 1:].max()) <= 4.0 + 1e-5
    res["loss"].backward()
    g = o["semantic_visual_tokens"].grad
    assert float(g[:, 1:].abs().sum()) > 0.0                                           # commitment reaches the raw local token
    rad = (g[:, 1:] * z[:, 1:].detach()).sum(-1).abs() / (g[:, 1:].norm(dim=-1) * z[:, 1:].detach().norm(dim=-1))
    assert float(rad.max()) < 1e-4, float(rad.max())                                   # ... tangentially
    rad0 = (g[:, 0] * z[:, 0].detach()).sum(-1).abs() / (g[:, 0].norm(dim=-1) * z[:, 0].detach().norm(dim=-1))
    assert float(rad0.max()) > 1e-2                                                    # positive control: slot 0 is not tangential
    off = _crit_s("--lambda_vq", "0.5", sphere=False)(outputs=_forward(m1, _inputs(), with_text=True), epoch=0)["loss_vq"]
    assert abs(float(off) - float(res["loss_vq"])) > 1e-3                              # without the criterion flag the raw token is read
    o_bad = _forward(m1, _inputs(), with_text=True); o_bad["quantizer_input"] = None
    with pytest.raises(ValueError, match="quantizer_input"):
        crit(outputs=o_bad, epoch=0)
    o_off = _forward(m0, _inputs(), with_text=True)                                    # default-off criterion never reads quantizer_input
    a = _crit_s("--lambda_vq", "0.5", sphere=False)(outputs=o_off, epoch=0)["loss_vq"]
    o_off["quantizer_input"] = torch.full_like(o_off["quantizer_input"], 1e3)
    b = _crit_s("--lambda_vq", "0.5", sphere=False)(outputs=o_off, epoch=0)["loss_vq"]
    assert torch.equal(a, b)


def test_u2s_criterion_xmodal_reads_both_consumed_inputs(tmp_path):
    _, m1 = _pair(tmp_path)
    o = _forward(m1, _inputs(), with_text=True)
    o["semantic_visual_tokens"].retain_grad(); o["text_part_tokens"].retain_grad()
    crit = _crit_s("--lambda_xmodal_commit", "0.5", "--xmodal_commit_skip_global")
    res = crit(outputs=o, epoch=0)
    z, t = o["semantic_visual_tokens"], o["text_part_tokens"]
    qv, qt = o["quantized_tokens_raw"], o["text_quantized_tokens"]
    a0 = 1 if crit.xmodal_commit_skip_global else 0
    assert a0 == 1                                                                     # the recipe's setting; slot 0 stays out
    want = 0.5 * ((2 * (1 - _cos(z[:, 1:], qt[:, 1:]))).mean() + (2 * (1 - _cos(t[:, 1:], qv[:, 1:]))).mean())
    assert torch.allclose(res["loss_xmodal_commit"], want, atol=1e-5), (float(res["loss_xmodal_commit"]), float(want))
    res["loss"].backward()
    for name, x in (("image", z), ("text", t)):
        g = x.grad[:, 1:]; v = x.detach()[:, 1:]
        assert float(g.abs().sum()) > 0.0, name
        rad = (g * v).sum(-1).abs() / (g.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-30)
        assert float(rad.max()) < 1e-4, (name, float(rad.max()))
    off = _crit_s("--lambda_xmodal_commit", "0.5", "--xmodal_commit_skip_global", sphere=False)(outputs=_forward(m1, _inputs(), with_text=True), epoch=0)
    assert abs(float(off["loss_xmodal_commit"]) - float(res["loss_xmodal_commit"])) > 1e-3
    o_bad = _forward(m1, _inputs(), with_text=True); o_bad["codeword_text_tokens"] = None
    with pytest.raises(ValueError, match="codeword_text_tokens"):
        crit(outputs=o_bad, epoch=0)


def test_u2s_text_code_kl_value_is_unchanged_at_fixed_weights(tmp_path):
    m0, m1 = _pair(tmp_path)
    o0, o1 = _forward(m0, _inputs(), with_text=True), _forward(m1, _inputs(), with_text=True)
    a = _crit_s("--lambda_text_code_kl", "0.5", sphere=False)(outputs=o0, epoch=0)["loss_text_code_kl"]
    b = _crit_s("--lambda_text_code_kl", "0.5")(outputs=o1, epoch=0)["loss_text_code_kl"]
    assert float(a) > 0.0 and torch.allclose(a, b, rtol=1e-4, atol=1e-6), (float(a), float(b))


def test_u2s_ste_gives_q_zero_and_bank0_ema_is_unchanged(tmp_path):
    m0, m1 = _pair(tmp_path)
    q = m1.quantizer
    names = ("codebooks", "cluster_size", "embed_avg", "embed_sqavg")
    before = {n: getattr(q, n).clone() for n in names}
    o1 = _forward(m1, _inputs(), with_text=True); o0 = _forward(m0, _inputs(), with_text=True)
    assert not torch.equal(q.codebooks[0], before["codebooks"][0])                     # bank 0 written (positive control)
    for n in names:
        assert torch.equal(getattr(q, n)[1:], before[n][1:]), n                        # rows 1.. never written
        assert torch.allclose(getattr(q, n)[0], getattr(m0.quantizer, n)[0], atol=1e-6), n   # bank 0 = the non-sphere run's
    gq, gv = _grads_of(m1, o1["quantized_tokens"].pow(2).sum())
    assert gq == 0.0                                                                   # STE: nothing reaches Q
    gq2, _ = _grads_of(m1, _forward(m1, _inputs(), with_text=True)["quantized_tokens_raw"].pow(2).sum())
    assert gq2 > 0.0                                                                   # positive control


def test_u2s_zero_token_policy_and_reload(tmp_path):
    path = _npz(tmp_path)[0]
    a = _model_args(codebook_update="ema", adapter_dropout=0.0, u2_local_codebook_npz=path, u2_sphere_local=True)
    m = _build(a, seed=0); q = m.quantizer; s = float(q.d_model) ** 0.5
    x = torch.zeros(2, M, q.d_model, requires_grad=True)
    u = q.project_local_to_sphere(x)
    assert torch.isfinite(u).all() and float(u.abs().sum()) == 0.0                     # a zero token stays zero
    u.sum().backward(); assert torch.isfinite(x.grad).all()
    y = torch.randn(2, M, q.d_model); u1 = q.project_local_to_sphere(y); u2 = q.project_local_to_sphere(u1)
    assert torch.allclose(u1, u2, atol=1e-5) and torch.equal(u1[:, 0], y[:, 0])        # idempotent; slot 0 as given
    assert torch.allclose(u1[:, 1:].norm(dim=-1), torch.full((2, M - 1), s), atol=1e-4)
    assert m.u2_meta["sphere_local"] is True and abs(m.u2_meta["scale"] - s) < 1e-12
    m.eval(); sd = m.state_dict()
    m2 = _build(a, seed=11); m2.load_state_dict(sd, strict=True); m2.eval()
    assert torch.allclose(m2.quantizer.get_effective_codebooks(), m.quantizer.get_effective_codebooks(), atol=1e-6)
    o1, o2 = _forward(m, _inputs(5), with_text=False), _forward(m2, _inputs(5), with_text=False)
    assert torch.equal(o1["codebook_indices"], o2["codebook_indices"])
    assert torch.allclose(o1["quantizer_input"], o2["quantizer_input"], atol=1e-6)
