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
