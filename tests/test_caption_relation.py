"""(2026-11-17, stage V8 arms A / B / C) caption-relation SupCon term on an extra canonical clean forward.

  --lambda_caption_relation (0 = off), --caption_relation_npz, --caption_relation_stage {prevq, quantized, bridge}
  dna_utils/caption_relation.py: relation masks (pos, neg) per local axis; everything else is unknown.

Drives the real parser, the real DNACodonHashLoss, the real model forward (synthetic CLIP), the real relation class on a synthetic
table and the real startup validator / loss-column builder.
"""
from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from config import Config
from dna_utils.caption_relation import CaptionRelation
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402

T = 0.3


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


# ------------------------------------------------------------------ synthetic relation table
def _write_relation(tmp_path, n=6):
    """6 training rows (trainset positions 0..5 = opt rows), 6 distinct images; axis 1 words: rows 0,1 share word 7, rows 2,3
    share word 8, row 4 has words {9}, row 5 has NO words (ineligible). Caption features: rows 0,1 close; 2,3 close; others apart."""
    cache = tmp_path / "cache"; cache.mkdir()
    ids = [f"img{i}" for i in range(n)]
    json.dump(ids, open(cache / "image_ids.json", "w"))
    g = np.random.default_rng(0)
    base = g.normal(size=(n, 5, 4)).astype(np.float32)
    base[1, 1:5] = base[0, 1:5] + 0.01                     # rows 0 / 1 near on every local axis
    base[3, 1:5] = base[2, 1:5] + 0.01
    np.save(cache / "text_part.f16.npy", base.astype(np.float16))
    cap = tmp_path / "captions.jsonl"; cap.write_text("{}\n")
    words = {0: [7], 1: [7], 2: [8], 3: [8], 4: [9], 5: []}
    z = {"opt": np.arange(n), "img": np.arange(n), "n_train": np.array(n), "t_pos": np.full(4, 0.5), "t_neg": np.full(4, 0.2)}
    for m in range(1, 5):
        indptr = np.concatenate([[0], np.cumsum([len(words[i]) for i in range(n)])]).astype(np.int64)
        z[f"indptr_{m}"] = indptr
        z[f"indices_{m}"] = np.concatenate([np.asarray(words[i], dtype=np.int64) for i in range(n)])
        z[f"valid_{m}"] = np.ones(n, dtype=bool)
    p = tmp_path / "rel.npz"; np.savez(p, **z)
    meta = {"npz_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "cache_dir": str(cache.resolve()), "caption_file": str(cap.resolve())}
    json.dump(meta, open(tmp_path / "rel.json", "w"))
    trainset = SimpleNamespace(_feat_cache_rows=list(range(n)))
    trainset.__len__ = lambda: n
    return p, cache, cap, _TS(n)


class _TS:
    def __init__(self, n):
        self._feat_cache_rows = list(range(n)); self.n = n

    def __len__(self):
        return self.n


def test_relation_masks_follow_the_rule(tmp_path):
    p, cache, cap, ts = _write_relation(tmp_path)
    r = CaptionRelation(str(p)); r.bind(ts, np.arange(6), str(cache), str(cap))
    rows = np.array([0, 1, 2, 3, 4, 5])
    for pos, neg in r.masks(rows):
        assert pos.dtype == bool and pos.shape == (6, 6)
        assert (pos == pos.T).all() and (neg == neg.T).all() and not (pos & neg).any()
        assert not pos.diagonal().any() and not neg.diagonal().any()
        assert pos[0, 1] and pos[2, 3]                       # shared word and close captions
        assert not pos[0, 2] and not pos[0, 4]
        assert not pos[5].any() and not neg[5].any()         # ineligible row: unknown to everyone, never a negative
    # a different word set with low cosine is a negative only when c <= t_neg; everything else stays unknown
    pos, neg = r.masks(rows)[0]
    T0 = r.T[:, 0]; c = T0 @ T0.T
    for i in range(5):
        for j in range(5):
            if i != j and not ({0: 7, 1: 7, 2: 8, 3: 8, 4: 9}[i] == {0: 7, 1: 7, 2: 8, 3: 8, 4: 9}[j]):
                assert neg[i, j] == (c[i, j] <= 0.2)


def test_relation_refuses_mismatch(tmp_path):
    p, cache, cap, ts = _write_relation(tmp_path)
    r = CaptionRelation(str(p))
    with pytest.raises(ValueError, match="opt rows"):
        r.bind(ts, np.arange(5), str(cache), str(cap))
    with pytest.raises(ValueError, match="cache dir"):
        r.bind(ts, np.arange(6), str(tmp_path), str(cap))
    with pytest.raises(RuntimeError, match="before bind"):
        CaptionRelation(str(p)).masks(np.arange(3))
    open(p, "ab").write(b"x")
    with pytest.raises(ValueError, match="sha256"):
        CaptionRelation(str(p))


# ------------------------------------------------------------------ parser / constructor / columns / validator
def test_parser_constructor_and_columns():
    a = _args()
    assert a.lambda_caption_relation == 0.0 and a.caption_relation_npz is None and a.caption_relation_stage == "prevq"
    with pytest.raises(SystemExit):
        _args("--caption_relation_stage", "soft")
    c = DNACodonHashLoss(SimpleNamespace())
    assert c.lambda_caption_relation == 0.0 and c._caption_relation is None
    with pytest.raises(ValueError, match="caption_relation_npz"):
        DNACodonHashLoss(SimpleNamespace(lambda_caption_relation=1.0))
    with pytest.raises(ValueError, match="caption_relation_stage"):
        DNACodonHashLoss(SimpleNamespace(caption_relation_stage="soft"))
    assert "loss_caption_relation" not in _build_active_loss_types(_args())
    on = _build_active_loss_types(_args("--lambda_caption_relation", "1.2"))
    assert "loss_caption_relation" in on and "caption_relation_coverage" in on


BASE = ("--use_paired_aug_ntxent", "--val_split_ratio", "0.1")


def test_validator_passes_defaults_and_the_three_arms(tmp_path):
    p, *_ = _write_relation(tmp_path)
    _validate_cibhash_path_args(_args())
    for st, extra in (("prevq", ()), ("quantized", ()), ("bridge", ("--codebook_update", "gradient"))):
        _validate_cibhash_path_args(_args(*BASE, *extra, "--lambda_caption_relation", "1.2", "--caption_relation_npz", str(p), "--caption_relation_stage", st))


@pytest.mark.parametrize("argv, needle", [
    (("--caption_relation_npz", "x.npz"), "need --lambda_caption_relation > 0"),
    (("--caption_relation_stage", "quantized"), "need --lambda_caption_relation > 0"),
    ((*BASE, "--lambda_caption_relation", "1.0"), "existing --caption_relation_npz"),
    ((*BASE, "--lambda_caption_relation", "1.0", "--caption_relation_npz", "/no/such.npz"), "existing --caption_relation_npz"),
    (("--val_split_ratio", "0.1", "--lambda_caption_relation", "1.0", "--caption_relation_npz", "@REL"), "use_paired_aug_ntxent"),
    (("--use_paired_aug_ntxent", "--lambda_caption_relation", "1.0", "--caption_relation_npz", "@REL"), "val_split_ratio"),
    ((*BASE, "--disable_text_supervision", "--lambda_caption_relation", "1.0", "--caption_relation_npz", "@REL"), "disable_text_supervision"),
    ((*BASE, "--lambda_caption_relation", "1.0", "--caption_relation_npz", "@REL", "--caption_relation_stage", "bridge"), "codebook_update gradient"),
    ((*BASE, "--lambda_caption_relation", "1.0", "--caption_relation_npz", "@REL", "--caption_relation_stage", "quantized", "--vq_bypass_epochs", "2"), "vq_bypass_epochs"),
])
def test_validator_refuses(tmp_path, argv, needle):
    p, *_ = _write_relation(tmp_path)
    argv = tuple(str(p) if x == "@REL" else x for x in argv)
    with pytest.raises(ValueError, match=needle):
        _validate_cibhash_path_args(_args(*argv))


# ------------------------------------------------------------------ the term itself
def _expected(tokens, masks, T):
    B, M, _ = tokens.shape; per = []
    for m in range(1, M):
        pos, neg = masks[m - 1]; v = F.normalize(tokens[:, m].double(), dim=-1); s = (v @ v.T) / T; li = []
        for i in range(B):
            P = [j for j in range(B) if pos[i, j]]; A = [j for j in range(B) if pos[i, j] or neg[i, j]]
            if not P:
                continue
            lse = torch.logsumexp(torch.stack([s[i, a] for a in A]), 0)
            li.append(-sum(s[i, p] - lse for p in P) / len(P))
        per.append(torch.stack(li).mean() if li else torch.zeros((), dtype=torch.float64))
    return torch.stack(per).sum() / (M - 1)                  # fixed mean over the local slots, uncovered slot = 0


def _masks(B=5, seed=0):
    g = torch.Generator().manual_seed(seed); out = []
    for _ in range(4):
        r = torch.rand(B, B, generator=g); r = (r + r.T) / 2
        pos = r > 0.75; neg = r < 0.35
        pos.fill_diagonal_(False); neg.fill_diagonal_(False)
        out.append((pos, neg))
    return out


def test_term_matches_the_hand_computation():
    tok = torch.randn(5, 5, 8, generator=torch.Generator().manual_seed(1)); masks = _masks()
    got, cov = DNACodonHashLoss._loss_caption_relation(tok, masks, T)
    assert torch.allclose(got.double(), _expected(tok, masks, T), atol=1e-5)
    assert torch.allclose(cov, torch.stack([p.any(1).float().mean() for p, _ in masks]))


def test_unknown_pairs_global_slot_and_uncovered_anchors_do_not_count():
    tok = torch.randn(5, 5, 8, generator=torch.Generator().manual_seed(2)); masks = _masks(seed=3)
    for p, n in masks:                                       # row 4 unknown to everyone and without positives
        p[4, :] = p[:, 4] = False; n[4, :] = n[:, 4] = False
    a, _ = DNACodonHashLoss._loss_caption_relation(tok, masks, T)
    tok2 = tok.clone(); tok2[4] = torch.randn(5, 8); tok2[:, 0] = torch.randn(5, 8)   # perturb the unknown row and the global slot
    b, _ = DNACodonHashLoss._loss_caption_relation(tok2, masks, T)
    assert torch.allclose(a, b)
    none = [(torch.zeros(5, 5, dtype=torch.bool), n) for _, n in masks]
    z, cov = DNACodonHashLoss._loss_caption_relation(tok, none, T)
    assert float(z) == 0.0 and float(cov.sum()) == 0.0
    bad = [(p, p) for p, _ in masks]
    with pytest.raises(ValueError, match="disjoint"):
        DNACodonHashLoss._loss_caption_relation(tok, bad, T)


def test_a_positive_with_no_negative_is_pulled_and_the_gradient_is_finite():
    tok = torch.randn(4, 5, 8, generator=torch.Generator().manual_seed(4), requires_grad=True)
    pos = torch.zeros(4, 4, dtype=torch.bool); pos[0, 1] = pos[1, 0] = True; neg = torch.zeros(4, 4, dtype=torch.bool)
    loss, cov = DNACodonHashLoss._loss_caption_relation(tok, [(pos, neg)] * 4, T)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)       # one positive alone in its denominator: log 1 = 0
    pos2 = pos.clone(); pos2[0, 2] = pos2[2, 0] = True
    loss2, _ = DNACodonHashLoss._loss_caption_relation(tok, [(pos2, neg)] * 4, T)
    g = torch.autograd.grad(loss2, tok)[0]
    assert torch.isfinite(g).all() and float(g[:, 1:].abs().sum()) > 0 and float(g[:, 0].abs().sum()) == 0.0


# ------------------------------------------------------------------ wiring through the loss forward
class _Stub:
    def __init__(self, masks):
        self._m = masks; self.bound = True; self.rows_seen = []

    def masks(self, rows):
        self.rows_seen.append(np.asarray(rows)); return [(p.numpy(), n.numpy()) for p, n in self._m]


LB = ("--hash_target_mode", "siglip_cos", "--lambda_cibhash_ntxent", "1.5", "--cibhash_ntxent_source", "visual_token",
      "--use_paired_aug_ntxent")


def _crit(stage="prevq", lam=1.2, masks=None):
    c = DNACodonHashLoss(_args(*LB, "--caption_relation_stage", stage) if stage != "prevq" else _args(*LB))
    c.lambda_caption_relation = lam
    c._caption_relation = _Stub(masks if masks is not None else _masks(B=_B, seed=5))
    return c


@pytest.fixture(scope="module")
def outs():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    return _forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, _inputs(99), with_text=True)


def test_off_is_unchanged_and_on_adds_exactly_lambda_times_the_term(outs):
    o1, o2, oc = outs; rows = torch.arange(_B)
    off = DNACodonHashLoss(_args(*LB))(outputs=o1, outputs_view2=o2, epoch=0)
    c = _crit(); on = c(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    for k in off:
        if torch.is_tensor(off[k]) and k != "loss":
            assert torch.equal(off[k], on[k]), k
    direct, _ = DNACodonHashLoss._loss_caption_relation(oc["semantic_visual_tokens"], c._caption_relation._m, c.cibhash_temperature)
    assert torch.allclose(on["loss_caption_relation"], direct)
    assert torch.allclose(on["loss"], off["loss"] + 1.2 * direct, atol=1e-6)
    assert np.array_equal(c._caption_relation.rows_seen[0], rows.numpy())
    # no clean forward and no rows (validation calls): no term, no keys changed, total unchanged
    v = _crit()(outputs=o1, outputs_view2=o2, epoch=0)
    assert torch.equal(v["loss"], off["loss"]) and float(v["loss_caption_relation"]) == 0.0
    with pytest.raises(RuntimeError, match="BOTH"):
        _crit()(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc)
    with pytest.raises(RuntimeError, match="BOTH"):
        _crit()(outputs=o1, outputs_view2=o2, epoch=0, rows=rows)


def test_each_stage_reads_its_tokens(outs):
    o1, o2, oc = outs; seen = {}
    for st in ("prevq", "quantized", "bridge"):
        c = _crit(stage=st); orig = c._loss_caption_relation

        def rec(tok, masks, T, st=st, orig=orig):
            seen[st] = tok; return orig(tok, masks, T)
        c._loss_caption_relation = rec
        c(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=torch.arange(_B))
    assert seen["prevq"] is oc["semantic_visual_tokens"] and seen["quantized"] is oc["quantized_tokens"]
    assert torch.allclose(seen["bridge"], oc["quantized_tokens_raw"]) and torch.allclose(seen["quantized"], oc["quantized_tokens_raw"], atol=1e-6)
    assert not torch.allclose(seen["prevq"], seen["quantized"], atol=1e-3)


# ------------------------------------------------------------------ gradients of the three stages
def _grads(stage, update):
    m = _build(_model_args(adapter_dropout=0.0, codebook_update=update), seed=3)
    oc = _forward(m, _inputs(77), with_text=True)
    c = _crit(stage=stage)
    tok = c._caption_relation_tokens(oc)
    loss, _ = c._loss_caption_relation(tok, c._caption_relation._m, T)
    z = oc["quantizer_input"]; cb = m.quantizer.codebooks
    targets = [z] + ([cb] if cb.requires_grad else [])
    g = torch.autograd.grad(loss, targets, allow_unused=True, retain_graph=True)
    gt = torch.autograd.grad(loss, tok, retain_graph=True)[0] if tok.requires_grad else None
    return m, oc, g, gt


def test_bridge_gives_unit_gradient_to_z_and_to_the_selected_codewords_only():
    m, oc, (gz, gcb), gt = _grads("bridge", "gradient")
    assert torch.allclose(gz, gt, atol=1e-6)                              # identity to z, once
    idx = oc["codebook_indices"]; want = torch.zeros_like(m.quantizer.codebooks)
    for b in range(idx.shape[0]):
        for k in range(idx.shape[1]):
            want[k, idx[b, k]] += gt[b, k]
    assert torch.allclose(gcb, want, atol=1e-6) and float(gcb.abs().sum()) > 0
    used = torch.zeros(m.quantizer.codebooks.shape[:2], dtype=torch.bool)
    for k in range(idx.shape[1]):
        used[k, idx[:, k]] = True
    assert float(gcb[~used].abs().sum()) == 0.0                           # unselected codewords get nothing
    assert torch.allclose(oc["quantized_tokens"], oc["quantized_tokens_raw"], atol=1e-6)   # B and C forward values agree


def test_quantized_stage_sends_no_gradient_to_the_bank_and_prevq_none_to_q():
    m, oc, (gz, gcb), gt = _grads("quantized", "gradient")
    assert gcb is None or float(gcb.abs().sum()) == 0.0
    assert torch.allclose(gz, gt, atol=1e-6)
    m2, _, g2, _ = _grads("bridge", "ema")                                  # EMA bank is a buffer: no bank gradient
    assert not m2.quantizer.codebooks.requires_grad and len(g2) == 1


def test_gradient_mode_bank_is_a_parameter_with_the_same_initial_values_and_no_ema_write():
    me = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"), seed=11)
    mg = _build(_model_args(adapter_dropout=0.0, codebook_update="gradient"), seed=11)
    assert isinstance(mg.quantizer.codebooks, torch.nn.Parameter) and not isinstance(me.quantizer.codebooks, torch.nn.Parameter)
    assert torch.equal(me.quantizer.codebooks, mg.quantizer.codebooks.detach())
    assert any(p is mg.quantizer.codebooks for p in mg.parameters())
    before = mg.quantizer.codebooks.detach().clone(); _forward(mg, _inputs(5), with_text=True)
    assert torch.equal(before, mg.quantizer.codebooks.detach())
    eb = me.quantizer.codebooks.clone(); _forward(me, _inputs(5), with_text=True)
    assert not torch.equal(eb, me.quantizer.codebooks)                     # control: an EMA forward does write


def test_the_clean_forward_with_ema_skip_writes_no_quantizer_state_and_draws_no_rng():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema"), seed=13)
    _forward(m, _inputs(6), with_text=True)                                # one normal step first
    q = m.quantizer
    snap = {k: getattr(q, k).clone() for k in ("codebooks", "cluster_size", "embed_avg", "embed_sqavg", "_revive_step")}
    rng = torch.get_rng_state()
    q._ema_skip_once = True
    m(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
      cached_visual_tokens_raw=_inputs(8)["cached_visual_tokens_raw"], cached_visual_global=_inputs(8)["cached_visual_global"],
      cached_text_part_raw=_inputs(8)["cached_text_part_raw"], cached_has_text=torch.ones(_B, dtype=torch.bool))
    assert all(torch.equal(v, getattr(q, k)) for k, v in snap.items())
    assert torch.equal(rng, torch.get_rng_state())
    assert q._ema_skip_once is False


def test_sparse_coverage_does_not_upweight_the_covered_slot():
    tok = torch.randn(5, 5, 8, generator=torch.Generator().manual_seed(9)); masks = _masks(seed=10)
    full, _ = DNACodonHashLoss._loss_caption_relation(tok, masks, T)
    one = [masks[0]] + [(torch.zeros(5, 5, dtype=torch.bool), n) for _, n in masks[1:]]
    got, cov = DNACodonHashLoss._loss_caption_relation(tok, one, T)
    slot1, _ = DNACodonHashLoss._loss_caption_relation(tok[:, :2], [masks[0]], T)   # slot 1 alone (M = 2: one local slot)
    assert torch.allclose(got, slot1 / 4, atol=1e-6)                 # slot 1 keeps its 1/4 share; the empty slots count as 0
    assert float(slot1) > 0 and float(full) > 0
    assert float(cov[1:].sum()) == 0.0


def test_axis_count_must_match_the_local_slots():
    tok = torch.randn(5, 6, 8)
    with pytest.raises(ValueError, match="local axes"):
        DNACodonHashLoss._loss_caption_relation(tok, _masks(), T)


def test_first_batch_gradient_report_survives_a_batch_without_any_positive():
    """(audit_v8_semantic_implementation item 1) a batch with no relation positive on any axis gives a detached zero; the report helper
    must return 0.0 instead of raising, and must still measure a real term."""
    from train_siglip2 import _weighted_grad_norm
    w = torch.nn.Parameter(torch.randn(3, 4))
    tok = (w @ torch.randn(4, 8)).unsqueeze(0).expand(5, 3, 8).reshape(5, 3, 8) + torch.randn(5, 3, 8)
    tok = torch.cat([tok, tok[:, :2]], dim=1)                                  # [5, 5, 8]
    none = [(torch.zeros(5, 5, dtype=torch.bool), torch.ones(5, 5, dtype=torch.bool).fill_diagonal_(False))] * 4
    zero, cov = DNACodonHashLoss._loss_caption_relation(tok, none, T)
    assert not zero.requires_grad and float(cov.sum()) == 0.0
    assert _weighted_grad_norm(1.2, zero, [w]) == 0.0
    assert _weighted_grad_norm(0.0, tok.sum(), [w]) == 0.0
    real, _ = DNACodonHashLoss._loss_caption_relation(tok, _masks(seed=12), T)
    assert real.requires_grad and _weighted_grad_norm(1.2, real, [w]) > 0.0
    assert w.grad is None                                                     # the report never writes .grad
